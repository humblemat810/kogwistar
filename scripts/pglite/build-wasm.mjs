// Build the kogwistar core WebAssembly module for the browser proof.
//
// The build uses cargo and the wasm-bindgen CLI directly instead of wasm-pack:
// wasm-pack parses the crate manifest itself and cannot read the workspace
// inherited fields (license.workspace = true) that this repository uses.
//
// The wasm-bindgen CLI version is the one pinned in rust/Cargo.lock. A CLI
// installed under rust/.tools/wasm-bindgen-<version> is preferred, so the
// build never replaces a different version that another crate needs.

import { execFileSync } from 'node:child_process'
import { existsSync, mkdirSync, readFileSync, rmSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const rustRoot = resolve(here, '..', '..', 'rust')
const crateName = 'kogwistar-wasm'
const artifactName = 'kogwistar_wasm'
const outDir = join(here, 'browser', 'pkg')

function lockedBindgenVersion() {
  const lock = readFileSync(join(rustRoot, 'Cargo.lock'), 'utf8')
  const match = lock.match(/name = "wasm-bindgen"\nversion = "([^"]+)"/)
  if (!match) throw new Error('wasm-bindgen is not pinned in rust/Cargo.lock')
  return match[1]
}

function bindgenExecutable(version) {
  const name = process.platform === 'win32' ? 'wasm-bindgen.exe' : 'wasm-bindgen'
  const local = join(rustRoot, '.tools', `wasm-bindgen-${version}`, 'bin', name)
  if (existsSync(local)) return local
  return name
}

function run(command, args, cwd) {
  console.log(`> ${command} ${args.join(' ')}`)
  execFileSync(command, args, { cwd, stdio: 'inherit' })
}

const version = lockedBindgenVersion()
run('cargo', ['build', '--target', 'wasm32-unknown-unknown', '-p', crateName, '--locked'], rustRoot)

rmSync(outDir, { recursive: true, force: true })
mkdirSync(outDir, { recursive: true })

const wasm = join(rustRoot, 'target', 'wasm32-unknown-unknown', 'debug', `${artifactName}.wasm`)
if (!existsSync(wasm)) throw new Error(`cargo did not produce ${wasm}`)
run(bindgenExecutable(version), [wasm, '--out-dir', outDir, '--target', 'web'], rustRoot)

console.log(`built ${artifactName} into ${outDir}`)
