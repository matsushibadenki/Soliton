import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

export function pinnedStrataTree(root) {
  const tree = readFileSync(resolve(root, 'src-tauri/strata-revision.txt'), 'utf8').trim();
  if (!/^[0-9a-f]{40}$/.test(tree)) throw new Error('Invalid pinned Strata source tree');
  const committedTree = execFileSync('git', ['rev-parse', '--verify', 'HEAD:Strata-apple'], {
    cwd: root, encoding: 'utf8',
  }).trim();
  if (tree !== committedTree) throw new Error('Committed Strata-apple source does not match distribution pin');
  return tree;
}
