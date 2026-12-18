import { build } from 'esbuild';
import { copyFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';
const root = fileURLToPath(new URL('.', import.meta.url));
const temp = join(root, '.build');
await rm(temp, {recursive:true, force:true});
await mkdir(temp);
try {
  const result = await build({absWorkingDir:root,entryPoints:['src/app.tsx'],bundle:true,minify:true,format:'iife',outfile:join(temp,'app.js'),jsx:'automatic',define:{'process.env.NODE_ENV':'"production"'},legalComments:'eof',metafile:true});
  const packages = new Set(Object.keys(result.metafile.inputs).filter(p=>p.includes('node_modules/')).map(p=>{ const parts=p.split('node_modules/').pop().split('/'); return parts[0].startsWith('@') ? parts.slice(0,2).join('/') : parts[0]; }));
  const licensed = ['react','react-dom','scheduler'];
  for (const name of packages) if (!licensed.includes(name)) throw new Error(`Missing license for ${name}`);
  for (const name of licensed) if (!packages.has(name)) throw new Error(`Unused license entry for ${name}`);
  await Promise.all(['index.html', 'app.css'].map(name => copyFile(join(root,'src',name), join(temp,name))));
  const licenses = await Promise.all(licensed.map(async name => `${name}\n\n${await readFile(join(root,'node_modules',name,'LICENSE'), 'utf8')}`));
  await writeFile(join(temp,'THIRD_PARTY_LICENSES.txt'), licenses.join('\n'));
  await mkdir(join(root,'dist'), {recursive:true});
  await Promise.all(['index.html','app.css','app.js','THIRD_PARTY_LICENSES.txt'].map(name=>copyFile(join(temp,name),join(root,'dist',name))));
} finally { await rm(temp, {recursive:true, force:true}); }
