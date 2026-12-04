// PGlite socket server for the kogwistar Rust PGlite proof of concept.
//
// PGlite is Postgres compiled to WebAssembly. This server exposes one PGlite
// database over a TCP socket that speaks the Postgres wire protocol, so the
// Rust `kogwistar-store-postgres` crate can talk to it with `tokio-postgres`
// and `NoTls` unchanged.
//
// PGlite is single-connection by default, so the server multiplexer is enabled
// with `maxConnections`; queries from concurrent clients are queued at the
// query level.

import { PGlite } from '@electric-sql/pglite'
import { vector } from '@electric-sql/pglite-pgvector'
import { PGLiteSocketServer } from '@electric-sql/pglite-socket'

const port = Number.parseInt(process.env.PGLITE_PORT ?? '5432', 10)
const host = process.env.PGLITE_HOST ?? '127.0.0.1'
const dataDir = process.env.PGLITE_DATA_DIR ?? './.pglite-data'
const maxConnections = Number.parseInt(process.env.PGLITE_MAX_CONNECTIONS ?? '8', 10)

const db = await PGlite.create({ dataDir, extensions: { vector } })
await db.exec('CREATE EXTENSION IF NOT EXISTS vector')
const version = await db.query('SELECT version()')
console.log(`pglite ready: ${version.rows[0].version}`)

const server = new PGLiteSocketServer({ db, port, host, maxConnections })
await server.start()
console.log(`pglite socket listening on ${host}:${port} (max ${maxConnections} connections)`)

async function shutdown() {
  await server.stop()
  await db.close()
  process.exit(0)
}

process.on('SIGINT', shutdown)
process.on('SIGTERM', shutdown)
