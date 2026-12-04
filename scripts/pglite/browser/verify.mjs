// Browser verification for the kogwistar core wasm + PGlite proof of concept.
//
// This does NOT trust a green page. It asserts facts that can only be true if
// the kogwistar Rust really ran as WebAssembly and really called the in-page
// PGlite database:
//
//   1. the kogwistar wasm module loaded and reports its Rust marker,
//   2. Rust bound the database and asked it for its version over the
//      wasm-bindgen boundary,
//   3. the version Rust received proves the database is a WebAssembly Postgres,
//   4. the real default workflow graph round trips and is internally
//      consistent, and a proposal can cite the loaded edge as grounding
//      evidence,
//   5. the conflict/update path works with the scoped identity conflict
//      target,
//   6. NEGATIVE CONTROL: blocking the kogwistar wasm makes the page fail,
//   7. NEGATIVE CONTROL: blocking the PGlite wasm makes the page fail too.
//
// Usage: node verify.mjs [--browser chromium|firefox]

import { createServer } from 'node:http'
import { readFile, stat } from 'node:fs/promises'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const pocRoot = resolve(here, '..')
const pgliteDist = join(pocRoot, 'node_modules', '@electric-sql', 'pglite', 'dist')
const pgvectorDist = join(pocRoot, 'node_modules', '@electric-sql', 'pglite-pgvector', 'dist')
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
  if (urlPath.startsWith('/pkg/')) return join(pkgDir, urlPath.slice('/pkg/'.length))
  if (urlPath.startsWith('/vendor/pglite/')) {
    return join(pgliteDist, urlPath.slice('/vendor/pglite/'.length))
  }
  if (urlPath.startsWith('/vendor/pglite-pgvector/')) {
    return join(pgvectorDist, urlPath.slice('/vendor/pglite-pgvector/'.length))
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

async function collectProof(page, base) {
  await page.goto(base, { waitUntil: 'load' })
  await page
    .waitForFunction(() => window.__PGLITE_PROOF_DONE__ === true, null, { timeout: 180000 })
    .catch(() => undefined)
  return page.evaluate(() => window.__PGLITE_PROOF__ ?? { ok: false })
}

async function run() {
  const requested = process.argv.includes('--browser')
    ? process.argv[process.argv.indexOf('--browser') + 1]
    : 'chromium'
  const playwright = await loadPlaywright()
  const server = createServer(serve)
  await new Promise((done) => server.listen(0, '127.0.0.1', done))
  const { port } = server.address()
  const base = `http://127.0.0.1:${port}/`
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
    const proof = await collectProof(page, base)

    console.log(`browser: ${browserName}`)
    console.log(JSON.stringify(proof, null, 2))

    const graph = proof.workflowGraph ?? {}

    check('page reports success', proof.ok === true, proof.error)
    check(
      'kogwistar rust wasm module loaded',
      proof.kogwistarModuleMarker === 'kogwistar-core-wasm',
      proof.kogwistarModuleMarker,
    )
    check('rust bound the pglite database', proof.databaseBound === true)
    check(
      'rust queried the database over wasm-bindgen',
      typeof proof.rustServerVersion === 'string' && /wasm/i.test(proof.rustServerVersion),
      proof.rustServerVersion,
    )
    check('ran in a browser realm', proof.isBrowserRealm === true, proof.userAgent)
    check('WebAssembly available', proof.webAssemblySupported === true)

    check(
      'workflow graph loaded: two nodes and one edge',
      graph.nodes_loaded === 2 && graph.edges_loaded === 1,
      `nodes=${graph.nodes_loaded} edges=${graph.edges_loaded}`,
    )
    check(
      'workflow graph identifiers round tripped',
      graph.workflow_id === 'wf-graph-contract' &&
        graph.edge_id === 'start-finish' &&
        graph.edge_relation === 'wf_next',
      `${graph.workflow_id}/${graph.edge_id}/${graph.edge_relation}`,
    )
    check(
      'edge endpoints resolve to loaded nodes',
      graph.endpoints_resolve === true,
      JSON.stringify([graph.edge_source_ids, graph.edge_target_ids]),
    )
    check(
      'edge is classified as a regular edge, not a hyperedge',
      graph.edge_is_hyperedge === false,
      `edge_is_hyperedge=${graph.edge_is_hyperedge}`,
    )
    check(
      'the loaded edge can ground a proposal as evidence',
      graph.edge_evidence_accepted === true,
      `edge_evidence_accepted=${graph.edge_evidence_accepted}`,
    )
    check(
      'a proposal citing unknown evidence is rejected',
      graph.missing_evidence_rejected === true,
      `missing_evidence_rejected=${graph.missing_evidence_rejected}`,
    )
    check(
      'workflow graph is internally consistent',
      graph.consistent === true,
      `consistent=${graph.consistent}`,
    )
    check(
      'the scoped identity conflict/update path works',
      proof.updatePathSucceeded === true,
      `update_path=${proof.updatePathSucceeded}`,
    )
    check(
      'pgvector similarity query returned ranked matches',
      Array.isArray(proof.graphDemo?.vector_matches) &&
        proof.graphDemo.vector_matches.length >= 1 &&
        proof.graphDemo.vector_matches[0].id === 'wasm-node-alpha' &&
        proof.graphDemo.vector_matches[0].distance === 0,
      JSON.stringify(proof.graphDemo?.vector_matches),
    )
    await context.close()

    // Negative control 1: block the kogwistar wasm. The Rust must not run.
    const blockedRustContext = await browser.newContext()
    await blockedRustContext.route('**/kogwistar_wasm_poc_bg.wasm', (route) => route.abort())
    const blockedRustPage = await blockedRustContext.newPage()
    const blockedRust = await collectProof(blockedRustPage, base)
    check(
      'negative control: blocking the kogwistar wasm stops the rust path',
      blockedRust.ok === false && blockedRust.rustExecuted !== true,
      blockedRust.error ? blockedRust.error.split('\n')[0] : `stage=${blockedRust.stage}`,
    )
    check(
      'negative control: failure happened while loading the kogwistar wasm',
      blockedRust.stage === 'load-kogwistar-wasm',
      `stage=${blockedRust.stage ?? 'unknown'}`,
    )
    await blockedRustContext.close()

    // Negative control 2: block the PGlite wasm. Nothing can run.
    const blockedPgliteContext = await browser.newContext()
    await blockedPgliteContext.route('**/pglite.wasm', (route) => route.abort())
    const blockedPglitePage = await blockedPgliteContext.newPage()
    const blockedPglite = await collectProof(blockedPglitePage, base)
    check(
      'negative control: blocking the pglite wasm stops the page',
      blockedPglite.ok === false,
      blockedPglite.error ? blockedPglite.error.split('\n')[0] : `stage=${blockedPglite.stage}`,
    )
    await blockedPgliteContext.close()
  } finally {
    await browser.close()
    server.close()
  }

  if (failures.length) {
    console.error(`\n${failures.length} browser check(s) failed: ${failures.join(', ')}`)
    process.exit(1)
  }
  console.log('\nall browser checks passed')
}

run().catch((error) => {
  console.error(error)
  process.exit(1)
})
