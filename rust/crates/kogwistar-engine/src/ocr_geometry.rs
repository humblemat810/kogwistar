use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ScanQuality {
    Low,
    Medium,
    High,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct Box2d {
    pub box_2d: [u32; 4],
    pub label: String,
    pub id: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct NonTextBox2d {
    pub description: String,
    pub box_2d: [u32; 4],
    pub id: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct TextCluster {
    pub text: String,
    pub bb_x_min: f64,
    pub bb_x_max: f64,
    pub bb_y_min: f64,
    pub bb_y_max: f64,
    pub cluster_number: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct NonTextCluster {
    pub description: String,
    pub bb_x_min: f64,
    pub bb_x_max: f64,
    pub bb_y_min: f64,
    pub bb_y_max: f64,
    pub cluster_number: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TextBox {
    pub text: String,
    pub bounding_box: [u32; 4],
    pub id: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct NonTextObject {
    pub text: String,
    pub bounding_box: [u32; 4],
    pub id: u32,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TextBoxResponse {
    pub text_blocks: Vec<TextBox>,
    pub non_text_blocks: Vec<NonTextObject>,
    pub meaningful_ordering: Vec<u32>,
    #[serde(default)]
    pub printed_page_number: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct OcrClusterResponse {
    #[serde(rename = "OCR_text_clusters")]
    pub ocr_text_clusters: Vec<TextCluster>,
    #[serde(rename = "non_text_objects")]
    pub non_text_objects: Vec<NonTextCluster>,
    #[serde(default)]
    pub is_empty_page: Option<bool>,
    #[serde(default)]
    pub printed_page_number: Option<String>,
    pub meaningful_ordering: Vec<u32>,
    pub page_x_min: f64,
    pub page_x_max: f64,
    pub page_y_min: f64,
    pub page_y_max: f64,
    pub estimated_rotation_degrees: f64,
    pub incomplete_words_on_edge: bool,
    pub incomplete_text: bool,
    pub data_loss_likelihood: f64,
    pub scan_quality: ScanQuality,
    pub contains_table: bool,
}

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum OcrClusterResponseError {
    #[error("is_empty_page conflicts with OCR_text_clusters")]
    EmptyPageClusterMismatch,
    #[error("OCR and non-text cluster numbers must be unique")]
    DuplicateClusterNumber,
    #[error("meaningful_ordering entries must be unique")]
    DuplicateMeaningfulOrdering,
}

impl OcrClusterResponse {
    pub fn validate(&self) -> Result<(), OcrClusterResponseError> {
        let is_empty_page = self.is_empty_page.unwrap_or(false);
        if is_empty_page == !self.ocr_text_clusters.is_empty() {
            return Err(OcrClusterResponseError::EmptyPageClusterMismatch);
        }

        let mut cluster_numbers = HashSet::new();
        let has_duplicate_cluster_number = self
            .non_text_objects
            .iter()
            .any(|cluster| !cluster_numbers.insert(cluster.cluster_number))
            || self
                .ocr_text_clusters
                .iter()
                .any(|cluster| !cluster_numbers.insert(cluster.cluster_number));
        if has_duplicate_cluster_number {
            return Err(OcrClusterResponseError::DuplicateClusterNumber);
        }

        let mut meaningful_ordering = HashSet::new();
        if self
            .meaningful_ordering
            .iter()
            .any(|cluster_number| !meaningful_ordering.insert(cluster_number))
        {
            return Err(OcrClusterResponseError::DuplicateMeaningfulOrdering);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn empty_page_cluster() -> OcrClusterResponse {
        serde_json::from_value(json!({
            "OCR_text_clusters": [],
            "non_text_objects": [],
            "meaningful_ordering": [],
            "is_empty_page": true,
            "printed_page_number": null,
            "page_x_min": 0.0,
            "page_x_max": 0.0,
            "page_y_min": 0.0,
            "page_y_max": 0.0,
            "estimated_rotation_degrees": 0.0,
            "incomplete_words_on_edge": false,
            "incomplete_text": false,
            "data_loss_likelihood": 0.0,
            "scan_quality": "high",
            "contains_table": false,
        }))
        .unwrap()
    }

    #[test]
    fn geometry_models_round_trip_python_wire_fields() {
        let box_2d = Box2d {
            box_2d: [1, 2, 30, 40],
            label: "heading".to_owned(),
            id: 0,
        };
        let text_cluster = TextCluster {
            text: "heading".to_owned(),
            bb_x_min: 2.0,
            bb_x_max: 40.0,
            bb_y_min: 1.0,
            bb_y_max: 30.0,
            cluster_number: 0,
        };
        let non_text_cluster = NonTextCluster {
            description: "figure".to_owned(),
            bb_x_min: 0.0,
            bb_x_max: 10.0,
            bb_y_min: 0.0,
            bb_y_max: 10.0,
            cluster_number: 1,
        };
        let response = OcrClusterResponse {
            ocr_text_clusters: vec![text_cluster.clone()],
            non_text_objects: vec![non_text_cluster.clone()],
            is_empty_page: Some(false),
            printed_page_number: Some("1".to_owned()),
            meaningful_ordering: vec![0],
            page_x_min: 0.0,
            page_x_max: 50.0,
            page_y_min: 0.0,
            page_y_max: 40.0,
            estimated_rotation_degrees: 0.0,
            incomplete_words_on_edge: false,
            incomplete_text: false,
            data_loss_likelihood: 0.0,
            scan_quality: ScanQuality::High,
            contains_table: false,
        };

        let wire = serde_json::to_value(&response).unwrap();
        assert!(wire.get("OCR_text_clusters").is_some());
        assert!(wire.get("non_text_objects").is_some());
        assert_eq!(wire["scan_quality"], json!("high"));
        assert_eq!(
            serde_json::to_value(&box_2d).unwrap()["box_2d"],
            json!([1, 2, 30, 40])
        );
        assert_eq!(
            serde_json::from_value::<OcrClusterResponse>(wire).unwrap(),
            response
        );
        assert!(response.validate().is_ok());
    }

    #[test]
    fn ocr_cluster_response_rejects_conflicting_cluster_numbers() {
        let mut response = empty_page_cluster();
        response.is_empty_page = Some(false);
        response.ocr_text_clusters.push(TextCluster {
            text: "first".to_owned(),
            bb_x_min: 0.0,
            bb_x_max: 1.0,
            bb_y_min: 0.0,
            bb_y_max: 1.0,
            cluster_number: 0,
        });
        response.non_text_objects.push(NonTextCluster {
            description: "figure".to_owned(),
            bb_x_min: 0.0,
            bb_x_max: 1.0,
            bb_y_min: 0.0,
            bb_y_max: 1.0,
            cluster_number: 0,
        });

        assert_eq!(
            response.validate(),
            Err(OcrClusterResponseError::DuplicateClusterNumber)
        );
    }

    #[test]
    fn ocr_cluster_response_rejects_duplicate_meaningful_ordering() {
        let mut response = empty_page_cluster();
        response.is_empty_page = Some(false);
        response.ocr_text_clusters.push(TextCluster {
            text: "first".to_owned(),
            bb_x_min: 0.0,
            bb_x_max: 1.0,
            bb_y_min: 0.0,
            bb_y_max: 1.0,
            cluster_number: 0,
        });
        response.meaningful_ordering = vec![0, 0];

        assert_eq!(
            response.validate(),
            Err(OcrClusterResponseError::DuplicateMeaningfulOrdering)
        );
    }

    #[test]
    fn ocr_cluster_response_rejects_empty_page_cluster_mismatch() {
        let mut response = empty_page_cluster();
        response.ocr_text_clusters.push(TextCluster {
            text: "text".to_owned(),
            bb_x_min: 0.0,
            bb_x_max: 1.0,
            bb_y_min: 0.0,
            bb_y_max: 1.0,
            cluster_number: 0,
        });

        assert_eq!(
            response.validate(),
            Err(OcrClusterResponseError::EmptyPageClusterMismatch)
        );
    }
}
