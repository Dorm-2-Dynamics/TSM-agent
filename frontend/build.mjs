import { build } from 'esbuild'
import { mkdir, copyFile } from 'node:fs/promises'
await mkdir('dist', {recursive: true})
await copyFile('index.html', 'dist/index.html')
await build({entryPoints:['src/app.tsx'], outdir:'dist', bundle:true, minify:true,
    jsx:'automatic', target:'es2020', legalComments:'eof', define:{'process.env.NODE_ENV':'"production"'}})

