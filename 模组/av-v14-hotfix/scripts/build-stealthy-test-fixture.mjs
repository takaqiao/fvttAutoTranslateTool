import fs from 'node:fs';
import {createHash} from 'node:crypto';
import vm from 'node:vm';

const paths = process.argv.slice(2);
if (paths.length !== 2) throw new Error('Usage: node scripts/build-stealthy-test-fixture.mjs /1.6.1/dist/main.min.js /1.5.0/dist/main.min.js');
const sha = text => createHash('sha256').update(text).digest('hex');
// dist/main.min.js of the release module.zip files.
const RELEASES = {
  '1.6.1': {bundleSha256: '3649942b5fc6ee2b1c8c54d3e015cb7b86080c9c96fa460b4668200359bad9d2', release: 'https://github.com/Eligarf/pf2e-stealthy/releases/tag/v1.6.1'},
  '1.5.0': {bundleSha256: 'ae99338f0f3587f48551bae272229340675937488cf0b61f67fdc7ba8725e548', release: 'https://github.com/Eligarf/pf2e-stealthy/releases/tag/v1.5.0'}
};

// Exact slice from the unique `anchor` (or from `start` after it) to the bracket closing the first one opened.
function slice(bundle, name, anchor, start = anchor) {
  const at = bundle.indexOf(anchor);
  if (at < 0 || bundle.indexOf(anchor, at + 1) >= 0) throw new Error(`${name}: anchor not unique`);
  const from = bundle.indexOf(start, at);
  let to = bundle.slice(from).search(/[{[]/) + from, depth = 0;
  for (; to < bundle.length; to++) if ('{['.includes(bundle[to])) depth++; else if ('}]'.includes(bundle[to]) && --depth === 0) break;
  to++;
  const text = bundle.slice(from, to);
  new vm.Script(`(${text})`);
  return {text, provenance: {start: from, end: to, sourceSha256: sha(text)}};
}
const [bundle161, bundle150] = paths.map((path, index) => {
  const text = fs.readFileSync(path, 'utf8'), version = Object.keys(RELEASES)[index];
  if (sha(text) !== RELEASES[version].bundleSha256) throw new Error(`Stealthy ${version} bundle digest mismatch`);
  return text;
});
const fragments = {
  '1.6.1': {
    resolveHide: slice(bundle161, 'resolveHide', 'function eo(o,e){'),
    slugs: slice(bundle161, 'SLUGS', 'C={avoidNotice:', '{avoidNotice:'),
    dos: slice(bundle161, 'DOS', 'var E={criticalFailure:', '{criticalFailure:'),
    stealth: slice(bundle161, 'STEALTH', 'p={observed:0,', '{observed:0,'),
    stealthLabels: slice(bundle161, 'STEALTH_LABELS', 'L=["observed",', '["observed",')
  },
  '1.5.0': {resolveHide: slice(bundle150, 'resolveHide', 'function Jt(o,t){')}
};
const fixture = {
  provenance: {
    extraction: 'Exact UTF-8 source slices of dist/main.min.js; start and end are offsets into the bundle.',
    ...Object.fromEntries(Object.entries(fragments).map(([version, parts]) => [version, {...RELEASES[version],
      fragments: Object.fromEntries(Object.entries(parts).map(([key, {provenance}]) => [key, provenance]))}]))
  },
  ...Object.fromEntries(Object.entries(fragments).map(([version, parts]) => [version,
    Object.fromEntries(Object.entries(parts).map(([key, {text}]) => [key, text]))]))
};
fs.writeFileSync(new URL('../tests/fixtures/stealthy-hide.json', import.meta.url), JSON.stringify(fixture, null, 2) + '\n');
