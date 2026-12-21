import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { transcript } from './decode.mjs';

const sha = data => createHash('sha256').update(data).digest('hex');
const suffix = '.replay.json';

function safeId(id) {
  if (typeof id !== 'string' || !/^[a-zA-Z0-9_-]{1,80}$/.test(id)
    || /^(con|prn|aux|nul|com\d|lpt\d)$/i.test(id)) throw new Error('invalid ID');
  return id;
}

export async function fetchPublic(id, request = fetch) {
  const response = await request(
    'https://realtime.riftatlas-workers.com/api/public-replays/' + safeId(id) + '?locale=en',
    {
      headers: { Accept: 'application/vnd.riftatlas.replay+json;version=2' },
      redirect: 'error', credentials: 'omit', signal: AbortSignal.timeout(30000),
    });
  if (!response.ok) throw new Error('public replay HTTP ' + response.status + ', use authorized offline input');
  return Buffer.from(await response.arrayBuffer());
}

function savePrivate(run, id, bytes, actions) {
  if (!process.env.TCG_DATA_DIR) throw new Error('set TCG_DATA_DIR');
  const root = fs.realpathSync(process.env.TCG_DATA_DIR);
  const repo = fs.realpathSync(path.resolve(import.meta.dirname, '../../../..'));
  if (root === repo || root.startsWith(repo + path.sep)) throw new Error('private data must stay outside Git');
  let dir = root;
  for (const part of ['replays', 'riftbound', 'evidence']) {
    dir = path.join(dir, part);
    if (!fs.existsSync(dir)) fs.mkdirSync(dir, { mode: 0o700 });
    if (fs.realpathSync(dir) !== dir) throw new Error('linked evidence directory');
  }
  dir = path.join(dir, safeId(run));
  fs.mkdirSync(dir, { mode: 0o700 });
  const options = { flag: 'wx', mode: 0o600 };
  fs.writeFileSync(path.join(dir, id + suffix), bytes, options);
  fs.writeFileSync(path.join(dir, id + '.ndjson'), actions, options);
}

export function verify(raw) {
  const replayDir = path.join(raw, 'replays');
  const actionDir = path.join(raw, 'actions');
  const names = fs.readdirSync(replayDir).filter(f => f.endsWith(suffix)).sort();
  const expected = new Set(fs.readdirSync(actionDir).filter(f => f.endsWith('.ndjson')));
  if (!names.length || names.length !== expected.size) throw new Error('unpaired evidence');
  let frames = 0;
  let actions = 0;
  let replayIndex = '';
  const actionIndex = [];
  for (const name of names) {
    const id = safeId(name.slice(0, -suffix.length));
    const key = id + '.ndjson';
    if (!expected.delete(key)) throw new Error('unpaired actions');
    const source = fs.readFileSync(path.join(replayDir, name));
    const result = transcript(source);
    if (!result.data.equals(fs.readFileSync(path.join(actionDir, key)))) throw new Error('action bytes mismatch');
    frames += result.frames;
    actions += result.actions;
    replayIndex += sha(source) + '  replays/' + name + '\n';
    actionIndex.push([key, sha(result.data)]);
  }
  actionIndex.sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0);
  return { matches: names.length, frames, actions, raw_sha256: sha(replayIndex),
    actions_sha256: sha(actionIndex.map(([key, hash]) => hash + '  actions/' + key + '\n').join('')) };
}

async function main() {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    id: { type: 'string' }, file: { type: 'string' }, raw: { type: 'string' }, run: { type: 'string' },
  } });
  const [command] = positionals;
  if (positionals.length !== 1) throw new Error('choose verify, import or fetch');
  if (command === 'verify') {
    if (!values.raw || Object.keys(values).length !== 1) throw new Error('verify --raw <root>');
    return verify(values.raw);
  }
  if (!['import', 'fetch'].includes(command) || values.raw || (command === 'import') !== !!values.file) {
    throw new Error('import --file <path> or fetch, both with --id <public ID> --run <new run>');
  }
  const id = safeId(values.id);
  const run = safeId(values.run);
  const bytes = values.file ? fs.readFileSync(values.file) : await fetchPublic(id);
  const result = transcript(bytes);
  savePrivate(run, id, bytes, result.data);
  return { frames: result.frames, actions: result.actions, raw_sha256: sha(bytes), actions_sha256: sha(result.data) };
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  main().then(summary => console.log(JSON.stringify(summary))).catch(error => {
    console.error(error.code || error.message);
    process.exitCode = 1;
  });
}
