//! Provider-neutral OCR rendering and batching primitives.
//!
//! Application OCR models and runtime/provider orchestration belong in
//! `kg-doc-parser`.  Keep this module limited to reusable mechanics so core
//! and parser runtimes can share them without duplicating model contracts.

use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};
use thiserror::Error;

pub trait OcrPagePayload: Serialize + DeserializeOwned {
    fn validate(&self) -> Result<(), String>;
}

pub trait OcrPageProvider<T> {
    fn ocr_page(&mut self, image_path: &Path, page_number: u32) -> Result<T, String>;
}

impl<F, T> OcrPageProvider<T> for F
where
    F: FnMut(&Path, u32) -> Result<T, String>,
{
    fn ocr_page(&mut self, image_path: &Path, page_number: u32) -> Result<T, String> {
        self(image_path, page_number)
    }
}

#[derive(Clone, Debug)]
pub struct OcrRenderRequest {
    pub pdf_path: PathBuf,
    pub output_dir: PathBuf,
    pub dpi: u32,
    pub first_page: Option<u32>,
    pub last_page: Option<u32>,
}

pub trait PdfPageRenderer {
    fn ensure_ready(&self) -> Result<(), String> {
        Ok(())
    }

    fn render(&mut self, request: &OcrRenderRequest) -> Result<Vec<PathBuf>, String>;
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcrBatchOptions {
    pub dpi: u32,
    pub first_page: Option<u32>,
    pub last_page: Option<u32>,
    pub skip_existing: bool,
    pub output_dir: Option<PathBuf>,
}

impl Default for OcrBatchOptions {
    fn default() -> Self {
        Self {
            dpi: 200,
            first_page: None,
            last_page: None,
            skip_existing: true,
            output_dir: None,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct OcrBatchResult<T> {
    pub pdf_path: PathBuf,
    pub total_pages: usize,
    pub completed: Vec<T>,
    pub failed: Vec<(u32, String)>,
    pub output_dir: Option<PathBuf>,
    pub started_at: f64,
    pub finished_at: Option<f64>,
}

impl<T> OcrBatchResult<T> {
    pub fn success_count(&self) -> usize {
        self.completed.len()
    }

    pub fn failure_count(&self) -> usize {
        self.failed.len()
    }
}

#[derive(Clone, Debug)]
pub struct PopplerPageRenderer {
    // Keep executable selection outside caller-provided configuration. A
    // trusted process may resolve `pdftoppm` through PATH, but model or document
    // input must not be able to choose an arbitrary program to execute.
    executable_path: PathBuf,
}

impl Default for PopplerPageRenderer {
    fn default() -> Self {
        Self {
            executable_path: PathBuf::from("pdftoppm"),
        }
    }
}

impl PopplerPageRenderer {
    #[cfg(test)]
    fn with_executable_path(executable_path: impl Into<PathBuf>) -> Self {
        Self {
            executable_path: executable_path.into(),
        }
    }

    fn validate_executable_path(&self) -> Result<(), String> {
        let Some(file_name) = self.executable_path.file_name().and_then(OsStr::to_str) else {
            return Err("invalid Poppler executable path: missing file name".to_owned());
        };
        let normalized = file_name.to_ascii_lowercase();
        if normalized == "pdftoppm" || normalized == "pdftoppm.exe" {
            Ok(())
        } else {
            Err(format!(
                "invalid Poppler executable '{file_name}': only 'pdftoppm' is allowed"
            ))
        }
    }

    pub fn poppler_available(&self) -> bool {
        Command::new(&self.executable_path)
            .arg("-v")
            .output()
            .map(|output| output.status.success())
            .unwrap_or(false)
    }
}

fn replace_file(source: &Path, destination: &Path) -> Result<(), String> {
    if destination.exists() {
        fs::remove_file(destination)
            .map_err(|error| format!("failed to replace rendered OCR page: {error}"))?;
    }
    fs::rename(source, destination)
        .map_err(|error| format!("failed to move rendered OCR page: {error}"))
}

impl PdfPageRenderer for PopplerPageRenderer {
    fn ensure_ready(&self) -> Result<(), String> {
        self.validate_executable_path()?;
        if self.poppler_available() {
            Ok(())
        } else {
            Err(
                "Poppler is not installed: the 'pdftoppm' binary was not found on PATH. \
                 Install Poppler to render PDF pages for OCR, or supply pre-rendered images \
                 and call the OCR provider directly."
                    .to_owned(),
            )
        }
    }

    fn render(&mut self, request: &OcrRenderRequest) -> Result<Vec<PathBuf>, String> {
        self.ensure_ready()?;
        let unique_suffix = format!(
            "{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or_default()
        );
        let render_dir = request.output_dir.join(format!(".render-{unique_suffix}"));
        fs::create_dir_all(&render_dir)
            .map_err(|error| format!("failed to create isolated OCR render directory: {error}"))?;
        let mut command = Command::new(&self.executable_path);
        command.arg("-png").arg("-r").arg(request.dpi.to_string());
        if let Some(first_page) = request.first_page {
            command.arg("-f").arg(first_page.to_string());
        }
        if let Some(last_page) = request.last_page {
            command.arg("-l").arg(last_page.to_string());
        }
        command.arg(&request.pdf_path).arg(render_dir.join("page"));

        let output = command
            .output()
            .map_err(|error| format!("failed to run pdftoppm: {error}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("pdftoppm failed: {}", stderr.trim()));
        }

        let mut pages = fs::read_dir(&render_dir)
            .map_err(|error| format!("failed to read rendered OCR pages: {error}"))?
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                let file_name = path.file_name()?.to_str()?.to_owned();
                let is_png = path
                    .extension()
                    .and_then(OsStr::to_str)
                    .is_some_and(|extension| extension.eq_ignore_ascii_case("png"));
                (file_name.starts_with("page") && is_png).then_some(path)
            })
            .collect::<Vec<_>>();
        pages.sort_by_key(|path| page_number_from_path(path).unwrap_or(u32::MAX));
        let mut result = Vec::with_capacity(pages.len());
        for (index, source_path) in pages.into_iter().enumerate() {
            let page_number =
                u32::try_from(index + 1).map_err(|_| "too many rendered pages".to_owned())?;
            let destination = request
                .output_dir
                .join(format!("page_{page_number:04}.png"));
            replace_file(&source_path, &destination)?;
            result.push(destination);
        }
        let _ = fs::remove_dir_all(&render_dir);
        Ok(result)
    }
}

pub fn poppler_available() -> bool {
    PopplerPageRenderer::default().poppler_available()
}

#[derive(Clone, Debug, Error)]
pub enum OcrBatchError {
    #[error("failed to resolve PDF path: {0}")]
    PdfPath(String),
    #[error("failed to create OCR output directory: {0}")]
    OutputDirectory(String),
    #[error("failed to render PDF pages: {0}")]
    Render(String),
}

pub fn run_ocr_batch<T: OcrPagePayload>(
    pdf_path: &Path,
    renderer: &mut dyn PdfPageRenderer,
    provider: &mut dyn OcrPageProvider<T>,
    options: OcrBatchOptions,
) -> Result<OcrBatchResult<T>, OcrBatchError> {
    renderer.ensure_ready().map_err(OcrBatchError::Render)?;

    let pdf_path = pdf_path
        .canonicalize()
        .map_err(|error| OcrBatchError::PdfPath(error.to_string()))?;
    let output_dir = options.output_dir.clone().unwrap_or_else(|| {
        let stem = pdf_path
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or("document");
        pdf_path.with_file_name(format!("{stem}_ocr_pages"))
    });
    fs::create_dir_all(&output_dir)
        .map_err(|error| OcrBatchError::OutputDirectory(error.to_string()))?;

    let pages = renderer
        .render(&OcrRenderRequest {
            pdf_path: pdf_path.clone(),
            output_dir: output_dir.clone(),
            dpi: options.dpi,
            first_page: options.first_page,
            last_page: options.last_page,
        })
        .map_err(OcrBatchError::Render)?;

    let mut result = OcrBatchResult {
        pdf_path,
        total_pages: pages.len(),
        completed: Vec::new(),
        failed: Vec::new(),
        output_dir: Some(output_dir.clone()),
        started_at: unix_seconds(),
        finished_at: None,
    };

    for (index, image_path) in pages.iter().enumerate() {
        let page_number = u32::try_from(index + 1)
            .map_err(|_| OcrBatchError::Render("too many rendered pages".to_owned()))?;
        let json_path = output_dir.join(format!("page_{page_number:04}.json"));
        if options.skip_existing && json_path.exists() {
            let cached = fs::read_to_string(&json_path)
                .ok()
                .and_then(|payload| serde_json::from_str::<T>(&payload).ok())
                .and_then(|payload| payload.validate().ok().map(|_| payload));
            if let Some(payload) = cached {
                result.completed.push(payload);
                continue;
            }
        }

        match provider.ocr_page(image_path, page_number) {
            Ok(payload) => {
                if let Err(error) = payload.validate() {
                    result.failed.push((page_number, error.to_string()));
                    continue;
                }
                if let Ok(serialized) = serde_json::to_string_pretty(&payload) {
                    let _ = fs::write(&json_path, serialized);
                }
                result.completed.push(payload);
            }
            Err(error) => {
                result.failed.push((page_number, error));
            }
        }
    }

    result.finished_at = Some(unix_seconds());
    Ok(result)
}

fn unix_seconds() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or_default()
}

fn page_number_from_path(path: &Path) -> Option<u32> {
    let stem = path.file_stem()?.to_str()?;
    let digits = stem
        .chars()
        .rev()
        .take_while(|character| character.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect::<String>();
    digits.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    #[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
    struct TestPagePayload {
        text: String,
        is_empty_page: bool,
    }

    impl OcrPagePayload for TestPagePayload {
        fn validate(&self) -> Result<(), String> {
            if self.is_empty_page == !self.text.is_empty() {
                return Err("is_empty_page conflicts with payload text".to_owned());
            }
            Ok(())
        }
    }

    fn empty_page_payload() -> TestPagePayload {
        TestPagePayload {
            text: String::new(),
            is_empty_page: true,
        }
    }

    struct FakeRenderer {
        page_numbers: Vec<u32>,
        seen_dpi: RefCell<Option<u32>>,
        seen_first_page: RefCell<Option<u32>>,
        seen_last_page: RefCell<Option<u32>>,
    }

    impl PdfPageRenderer for FakeRenderer {
        fn render(&mut self, request: &OcrRenderRequest) -> Result<Vec<PathBuf>, String> {
            *self.seen_dpi.borrow_mut() = Some(request.dpi);
            *self.seen_first_page.borrow_mut() = request.first_page;
            *self.seen_last_page.borrow_mut() = request.last_page;
            Ok(self
                .page_numbers
                .iter()
                .map(|page_number| {
                    request
                        .output_dir
                        .join(format!("page_{page_number:04}.png"))
                })
                .collect())
        }
    }

    #[test]
    fn batch_runner_aggregates_success_and_page_failures() {
        let temp_dir =
            std::env::temp_dir().join(format!("kogwistar-ocr-batch-result-{}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1, 2],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |image_path: &Path, page_number: u32| {
            if page_number == 1 {
                assert!(image_path.ends_with("page_0001.png"));
                Ok(empty_page_payload())
            } else {
                Err("timeout".to_owned())
            }
        };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions::default(),
        )
        .unwrap();

        assert_eq!(result.total_pages, 2);
        assert_eq!(result.success_count(), 1);
        assert_eq!(result.failure_count(), 1);
        assert_eq!(result.failed[0], (2, "timeout".to_owned()));
        assert!(result.finished_at.is_some());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_reuses_cached_page_json_when_enabled() {
        let temp_dir =
            std::env::temp_dir().join(format!("kogwistar-ocr-batch-cache-{}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let cached_path = temp_dir.join("page_0001.json");
        fs::write(
            &cached_path,
            serde_json::to_string(&empty_page_payload()).unwrap(),
        )
        .unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider =
            |_image_path: &Path, _page_number: u32| -> Result<TestPagePayload, String> {
                Err("provider should not run".to_owned())
            };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(result.success_count(), 1);
        assert_eq!(result.failure_count(), 0);
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_passes_page_range_and_writes_png_pages() {
        let temp_dir =
            std::env::temp_dir().join(format!("kogwistar-ocr-batch-range-{}", std::process::id()));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![3],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |image_path: &Path, page_number: u32| {
            fs::write(image_path, b"png").unwrap();
            assert_eq!(page_number, 1);
            Ok(TestPagePayload {
                text: "page text".to_owned(),
                is_empty_page: false,
            })
        };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                dpi: 150,
                first_page: Some(3),
                last_page: Some(3),
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(*renderer.seen_dpi.borrow(), Some(150));
        assert_eq!(*renderer.seen_first_page.borrow(), Some(3));
        assert_eq!(*renderer.seen_last_page.borrow(), Some(3));
        assert_eq!(result.success_count(), 1);
        assert!(temp_dir.join("page_0003.png").exists());
        assert!(temp_dir.join("page_0001.json").exists());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_ignores_invalid_cache_and_rewrites_provider_result() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-invalid-cache-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        fs::write(temp_dir.join("page_0001.json"), "{invalid").unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path, page_number: u32| {
            assert_eq!(page_number, 1);
            Ok(empty_page_payload())
        };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        let cached: TestPagePayload =
            serde_json::from_str(&fs::read_to_string(temp_dir.join("page_0001.json")).unwrap())
                .unwrap();
        assert_eq!(result.success_count(), 1);
        assert_eq!(result.completed[0], cached);
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_ignores_semantically_invalid_cache() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-invalid-model-cache-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let invalid_payload = TestPagePayload {
            text: "invalid".to_owned(),
            is_empty_page: true,
        };
        fs::write(
            temp_dir.join("page_0001.json"),
            serde_json::to_string(&invalid_payload).unwrap(),
        )
        .unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path, _page_number: u32| Ok(empty_page_payload());

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(result.success_count(), 1);
        assert_eq!(result.failure_count(), 0);
        let cached: TestPagePayload =
            serde_json::from_str(&fs::read_to_string(temp_dir.join("page_0001.json")).unwrap())
                .unwrap();
        assert!(cached.validate().is_ok());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_overwrites_cache_when_skip_existing_is_disabled() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-skip-disabled-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        fs::write(
            temp_dir.join("page_0001.json"),
            serde_json::to_string(&empty_page_payload()).unwrap(),
        )
        .unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path, _page_number: u32| {
            Ok(TestPagePayload {
                text: "called".to_owned(),
                is_empty_page: false,
            })
        };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                skip_existing: false,
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(result.completed[0].text, "called");
        let cached: TestPagePayload =
            serde_json::from_str(&fs::read_to_string(temp_dir.join("page_0001.json")).unwrap())
                .unwrap();
        assert_eq!(cached.text, "called");
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_does_not_write_json_when_provider_fails() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-failed-json-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path,
                            _page_number: u32|
         -> Result<TestPagePayload, String> { Err("boom".to_owned()) };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(result.failure_count(), 1);
        assert!(!temp_dir.join("page_0001.json").exists());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_rejects_invalid_provider_response() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-invalid-provider-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path, _page_number: u32| {
            Ok(TestPagePayload {
                text: "invalid".to_owned(),
                is_empty_page: true,
            })
        };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        )
        .unwrap();

        assert_eq!(result.success_count(), 0);
        assert_eq!(result.failure_count(), 1);
        assert!(result.failed[0].1.contains("is_empty_page"));
        assert!(!temp_dir.join("page_0001.json").exists());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn batch_runner_uses_default_output_dir_from_pdf_stem() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-default-dir-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("scan.pdf"), b"pdf").unwrap();
        let expected_output_dir = temp_dir.join("scan_ocr_pages");
        let mut renderer = FakeRenderer {
            page_numbers: vec![1],
            seen_dpi: RefCell::new(None),
            seen_first_page: RefCell::new(None),
            seen_last_page: RefCell::new(None),
        };
        let mut provider = |_image_path: &Path, _page_number: u32| Ok(empty_page_payload());

        let result = run_ocr_batch(
            &temp_dir.join("scan.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions::default(),
        )
        .unwrap();

        assert!(
            result
                .output_dir
                .as_deref()
                .is_some_and(|path| path.ends_with("scan_ocr_pages"))
        );
        assert!(fs::remove_dir_all(&expected_output_dir).is_ok());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn missing_poppler_renderer_fails_before_running_the_provider() {
        let temp_dir = std::env::temp_dir().join(format!(
            "kogwistar-ocr-batch-missing-poppler-{}",
            std::process::id()
        ));
        fs::create_dir_all(&temp_dir).unwrap();
        fs::write(temp_dir.join("doc.pdf"), b"pdf").unwrap();
        let mut renderer = PopplerPageRenderer::with_executable_path(
            PathBuf::from("kogwistar-definitely-missing-poppler").join("pdftoppm.exe"),
        );
        let mut provider =
            |_image_path: &Path, _page_number: u32| -> Result<TestPagePayload, String> {
                panic!("provider must not run when Poppler is unavailable")
            };

        let result = run_ocr_batch(
            &temp_dir.join("doc.pdf"),
            &mut renderer,
            &mut provider,
            OcrBatchOptions {
                output_dir: Some(temp_dir.clone()),
                ..OcrBatchOptions::default()
            },
        );

        assert!(result.is_err());
        assert!(fs::remove_dir_all(&temp_dir).is_ok());
    }

    #[test]
    fn default_poppler_renderer_uses_fixed_executable_name() {
        let renderer = PopplerPageRenderer::default();

        assert_eq!(renderer.executable_path, PathBuf::from("pdftoppm"));
    }

    #[test]
    fn poppler_renderer_rejects_non_pdftoppm_executable_name() {
        let renderer = PopplerPageRenderer::with_executable_path("malicious.exe");

        assert!(renderer.ensure_ready().is_err());
    }

    #[test]
    fn rendered_page_names_sort_by_numeric_page_number() {
        assert_eq!(page_number_from_path(Path::new("page-10.png")), Some(10));
        assert_eq!(page_number_from_path(Path::new("page_0002.png")), Some(2));
        assert_eq!(page_number_from_path(Path::new("page.png")), None);
    }
}
