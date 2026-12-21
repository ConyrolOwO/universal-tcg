import assert from 'node:assert/strict';
import test from 'node:test';
import { fetchPublic } from './atlas.mjs';
import { decodeReplayDoc, transcript } from './decode.mjs';

const ref = r => ({ r });
const obj = fields => ['o', Object.entries(fields)];
const arr = (...items) => ['a', items];
const doc = {
  format: 'riftatlas-replay', version: 2, root: ref(7),
  nodes: [obj({ id: 'b', at: 2, text: 'B' }), obj({ id: 'a', at: 1, text: 'A' }),
    arr(ref(0), ref(1)), obj({ log: ref(2) }), obj({ index: 0, state: ref(3) }),
    obj({ index: 1, state: ref(3) }), arr(ref(4), ref(5)), obj({ frames: ref(6) })],
};
const encode = value => Buffer.from(JSON.stringify(value));

test('shared logs are deduplicated, stably sorted and serialized without final LF', () => {
  const { frames, actions, data } = transcript(encode(doc));
  assert.equal(frames, 2);
  assert.equal(actions, 2);
  assert.equal(data.toString(), '{"frame":0,"at":1,"text":"A"}\n{"frame":0,"at":2,"text":"B"}');
});

test('reject invalid references, duplicate keys, unknown nodes, malformed metadata', () => {
  for (const node of [arr(ref(-1)), arr(ref(0)), arr(ref(1)), arr(ref(1.5)),
    arr({ r: 0, extra: true }), ['o', [['x', 1], ['x', 2]]], ['bad', []]]) {
    assert.throws(() => decodeReplayDoc({ ...doc, nodes: [node, ...doc.nodes] }), /DAG/);
  }
  assert.throws(() => decodeReplayDoc({ ...doc, root: ref(8) }));
  assert.throws(() => decodeReplayDoc({ ...doc, version: 1 }));
  assert.throws(() => transcript(Buffer.from('{')), /invalid UTF-8 JSON/);
  const broken = structuredClone(doc);
  broken.nodes[4] = obj({ index: 1, state: ref(3) });
  assert.throws(() => transcript(encode(broken)), /invalid frame/);
});

test('anonymous public request is restricted to a single ID; no live network', async () => {
  const mock = async (url, init) => {
    assert.equal(url, 'https://realtime.riftatlas-workers.com/api/public-replays/abc_123?locale=en');
    assert.deepEqual(Object.keys(init.headers), ['Accept']);
    assert.equal(init.redirect, 'error');
    assert.equal(init.credentials, 'omit');
    return new Response(encode(doc));
  };
  assert.deepEqual(await fetchPublic('abc_123', mock), encode(doc));
  await assert.rejects(fetchPublic('../other', mock), /invalid ID/);
  await assert.rejects(fetchPublic('abc_123', async () => new Response(null, { status: 403 })), /HTTP 403/);
});
