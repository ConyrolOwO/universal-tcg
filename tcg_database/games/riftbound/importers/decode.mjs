// RiftAtlas v2 stores arrays and objects in topological order.
const valid = (ok, message) => {
  if (!ok) throw new Error(message);
};

export function decodeReplayDoc(doc) {
  valid(doc?.format === 'riftatlas-replay' && doc.version === 2 && Array.isArray(doc.nodes),
    'expected riftatlas-replay v2');
  const decoded = [];
  function deref(value) {
    if (value === null || typeof value !== 'object') {
      valid(['string', 'boolean'].includes(typeof value) || value === null || Number.isFinite(value),
        'invalid scalar');
      return value;
    }
    valid(!Array.isArray(value) && Object.keys(value).length === 1 && Object.hasOwn(value, 'r')
      && Number.isSafeInteger(value.r) && value.r >= 0 && value.r < decoded.length,
    'invalid or forward DAG reference');
    return decoded[value.r];
  }

  for (const node of doc.nodes) {
    valid(Array.isArray(node) && node.length === 2 && Array.isArray(node[1]), 'invalid DAG node');
    const [kind, items] = node;
    if (kind === 'a') {
      decoded.push(items.map(deref));
      continue;
    }
    valid(kind === 'o', 'invalid DAG node kind');
    const obj = Object.create(null);
    for (const pair of items) {
      valid(Array.isArray(pair) && pair.length === 2 && typeof pair[0] === 'string'
        && !Object.hasOwn(obj, pair[0]), 'invalid or duplicate DAG key');
      obj[pair[0]] = deref(pair[1]);
    }
    decoded.push(obj);
  }
  const root = deref(typeof doc.root === 'number' ? { r: doc.root } : doc.root);
  valid(Array.isArray(root?.frames) && root.frames.length > 0, 'missing replay frames');
  return root;
}

export function transcript(bytes) {
  let doc;
  try {
    doc = JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
  } catch {
    throw new Error('invalid UTF-8 JSON');
  }
  const { frames } = decodeReplayDoc(doc);
  const seen = new Set();
  const actions = [];
  for (const [index, frame] of frames.entries()) {
    valid(frame?.index === index && Array.isArray(frame.state?.log), 'invalid frame or state log');
    for (const entry of frame.state.log) {
      valid(typeof entry?.id === 'string' && entry.id.length > 0 && Number.isFinite(entry.at)
        && typeof entry.text === 'string'
        && (entry.turnNumber === undefined || Number.isSafeInteger(entry.turnNumber))
        && [entry.authorPlayerId, entry.actionKind, entry.actionType].every(
          field => field === undefined || typeof field === 'string'), 'invalid log entry');
      if (seen.has(entry.id)) continue;
      seen.add(entry.id);
      actions.push({
        frame: index, at: entry.at, turn: entry.turnNumber, player: entry.authorPlayerId,
        kind: entry.actionKind, action: entry.actionType, text: entry.text,
      });
    }
  }
  actions.sort((a, b) => a.frame - b.frame || a.at - b.at);
  const data = Buffer.from(actions.map(row => JSON.stringify(row)).join('\n'));
  return { frames: frames.length, actions: actions.length, data };
}
