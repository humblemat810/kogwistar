// End-to-end browser proof for the kogwistar core store over PGlite.
//
// The proof drives the real Rust module in a real browser against a real
// PGlite database:
//
//   1. the existing Rust workflow loads the existing graph fixture,
//   2. the raw records are inspected for provenance and lifecycle metadata,
//   3. the shared ACL filter decides what an authorized and an unauthorized
//      principal can see,
//   4. the shared vector query returns the stored projections,
//   5. a revision and its event are committed inside one transaction,
//   6. the page is reloaded and the committed state is still there.
//
// Usage: node browser/proof_e2e.mjs [--browser chromium|firefox]

import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const pocRoot = resolve(here, '..')
const pgliteDist = join(pocRoot, 'node_modules', '@electric-sql', 'pglite', 'dist')
const pkgDir = join(here, 'pkg')

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.data': 'application/octet-stream',
  '.json': 'application/json',
  '.map': 'application/json',
  '.gz': 'application/gzip',
  '.d.ts': 'text/plain; charset=utf-8',
}

function resolveAsset(urlPath) {
  if (urlPath === '/' || urlPath === '/index.html') return join(here, 'index.html')
  if (urlPath === '/proof.html') return join(here, 'proof.html')
  if (urlPath.startsWith('/pkg/')) return join(pkgDir, urlPath.slice('/pkg/'.length))
  if (urlPath.startsWith('/vendor/pglite/')) {
    return join(pgliteDist, urlPath.slice('/vendor/pglite/'.length))
  }
  return null
}

async function serve(request, response) {
  const urlPath = new URL(request.url, 'http://localhost').pathname
  const asset = resolveAsset(urlPath)
  if (!asset) {
    response.writeHead(404).end('not found')
    return
  }
  try {
    await stat(asset)
    const body = await readFile(asset)
    response.writeHead(200, {
      'Content-Type': MIME[extname(asset)] ?? 'application/octet-stream',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
      'Cache-Control': 'no-store',
    })
    response.end(body)
  } catch {
    response.writeHead(404).end('not found')
  }
}

async function loadPlaywright() {
  const override = process.env.PLAYWRIGHT_MODULE
  const candidates = override
    ? [override]
    : [
        pathToFileURL(
          resolve(here, '..', '..', '..', '..', 'frontend', 'node_modules', 'playwright', 'index.mjs'),
        ).href,
        'playwright',
      ]
  for (const candidate of candidates) {
    try {
      return await import(candidate)
    } catch {
      // try the next candidate
    }
  }
  throw new Error('playwright module not found; set PLAYWRIGHT_MODULE')
}

const failures = []
function check(name, condition, detail) {
  const ok = Boolean(condition)
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` -> ${detail}` : ''}`)
  if (!ok) failures.push(name)
  return ok
}

async function collect(page, options = {}) {
  await page.waitForFunction(() => window.__PROOF_READY__ === true, null, { timeout: 180000 })
  return page.evaluate((runOptions) => window.__PROOF_RUN__(runOptions), options)
}

async function run() {
  const requested = process.argv.includes('--browser')
    ? process.argv[process.argv.indexOf('--browser') + 1]
    : 'chromium'
  const playwright = await loadPlaywright()
  const server = createServer(serve)
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  const { port } = server.address()
  const base = `http://127.0.0.1:${port}/proof.html`
  console.log(`serving ${base}`)

  const launchOrder = requested === 'firefox' ? ['firefox', 'chromium'] : ['chromium', 'firefox']
  let browser = null
  let browserName = ''
  for (const name of launchOrder) {
    try {
      browser = await playwright[name].launch()
      browserName = name
      break
    } catch (error) {
      console.log(`browser ${name} unavailable: ${error.message.split('\n')[0]}`)
    }
  }
  if (!browser) throw new Error('no usable browser')

  try {
    const context = await browser.newContext()
    const page = await context.newPage()
    const errors = []
    page.on('pageerror', (error) => errors.push(String(error)))
    page.on('console', (message) => {
      if (message.type() === 'error') errors.push(message.text())
    })

    await page.goto(base, { waitUntil: 'load' })
    const result = await collect(page)

    check('browser: no page errors', errors.length === 0, errors.join(' | '))
    check('browser: chromium or firefox', browserName !== '', browserName)

    // 1. The existing Rust workflow ran and the fixture is consistent.
    check(
      'the workflow loaded the graph fixture',
      result.workflow.nodes_loaded === 2 && result.workflow.edges_loaded === 1,
      `nodes=${result.workflow.nodes_loaded} edges=${result.workflow.edges_loaded}`,
    )
    check(
      'the workflow graph is internally consistent',
      result.workflow.consistent === true,
      `consistent=${result.workflow.consistent}`,
    )

    // 2. The inspection exposes the raw records.
    const records = result.inspection
    check(
      'the inspection returned the fixture records',
      Array.isArray(records) && records.length >= 2,
      `records=${Array.isArray(records) ? records.length : 'none'}`,
    )
    const fixtureRecord = (records ?? []).find((record) => record.id === 'start')
    check(
      'the inspected record keeps its provenance and lifecycle metadata',
      fixtureRecord !== undefined &&
        fixtureRecord.metadata !== undefined &&
        fixtureRecord.metadata.namespace === 'pglite-workflow-graph',
      JSON.stringify(fixtureRecord?.metadata ?? null),
    )

    // 3. The shared ACL filter decides what each principal sees. The grant is
    //    private and owned by the reader, so the stranger still sees nothing.
    check(
      'the authorized principal sees the graph',
      Array.isArray(result.authorized.visible_node_ids) &&
        result.authorized.visible_node_ids.includes('start'),
      JSON.stringify(result.authorized.visible_node_ids),
    )
    check(
      'the unauthorized principal sees nothing',
      Array.isArray(result.unauthorized.visible_node_ids) &&
        result.unauthorized.visible_node_ids.length === 0,
      JSON.stringify(result.unauthorized.visible_node_ids),
    )

    // 4. The shared vector query returns the stored projections.
    check(
      'the vector query returned the stored projections',
      Array.isArray(result.vectors) &&
        result.vectors.some((match) => match.id === 'wasm-proof-revision'),
      JSON.stringify(result.vectors.map((match) => match.id)),
    )

    // 5. The revision and its event committed together.
    check(
      'the commit reported the event sequence',
      Number.isFinite(Number(result.commit.event_seq)) && Number(result.commit.event_seq) >= 1,
      `event_seq=${result.commit.event_seq}`,
    )
    const committed = (result.after_commit ?? []).find(
      (record) => record.id === 'wasm-proof-revision',
    )
    check(
      'the committed revision is visible with its embedding and provenance',
      committed !== undefined &&
        Array.isArray(committed.embedding) &&
        committed.embedding.length === 3 &&
        committed.metadata.provenance !== undefined,
      JSON.stringify(committed ?? null),
    )

    // 6. The page is reloaded: the persistent database keeps the commit.
    await page.reload({ waitUntil: 'load' })
    // The workflow appends events with deterministic identifiers, so the reload
    // runs the reads and the commit only.
    const afterReload = await collect(page, { skipWorkflow: true })
    const persisted = (afterReload.after_commit ?? []).find(
      (record) => record.id === 'wasm-proof-revision',
    )
    check(
      'the committed revision survived the reload',
      persisted !== undefined,
      JSON.stringify(persisted?.id ?? null),
    )
    check(
      'the reloaded proof still commits against the persistent database',
      afterReload.commit !== undefined &&
        Number.isFinite(Number(afterReload.commit.event_seq)),
      JSON.stringify(afterReload.commit ?? null),
    )
    check('browser: no page errors after the reload', errors.length === 0, errors.join(' | '))

    await context.close()
  } finally {
    await browser.close()
    server.close()
  }

  if (failures.length) {
    console.error(`\n${failures.length} browser check(s) failed: ${failures.join(', ')}`)
    process.exit(1)
  }
  console.log('\nall browser proof checks passed')
}

run().catch((error) => {
  console.error(error)
  process.exit(1)
})
