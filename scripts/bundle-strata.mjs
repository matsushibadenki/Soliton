import { mkdirSync, mkdtempSync, renameSync, rmSync } from 'node:fs';
import { resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { pinnedStrataTree } from './strata-source.mjs';

const root = resolve(import.meta.dirname, '..');
const tree = pinnedStrataTree(root);
const resources = resolve(root, 'src-tauri/resources');
mkdirSync(resources, { recursive: true });
const work = mkdtempSync(resolve(resources, '.strata-source-'));
try {
  const archive = resolve(work, 'strata.tar.gz');
  execFileSync('git', ['archive', '--format=tar.gz', `--output=${archive}`, tree], {
    cwd: root, stdio: 'inherit',
  });
  renameSync(archive, resolve(resources, 'strata.tar.gz'));
} finally {
  rmSync(work, { recursive: true, force: true });
}
