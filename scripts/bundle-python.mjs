import { tmpdir } from 'node:os';
import { resolve } from 'node:path';
import { mkdirSync, mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { execFileSync, spawnSync } from 'node:child_process';
import { pinnedStrataTree } from './strata-source.mjs';
const root = resolve(import.meta.dirname, '..');
const install = resolve(root, '.soliton-runtime/python-build');
const python = resolve(install, 'cpython-3.12.16-macos-aarch64-none');
function run(cmd, args, options = {}) {
  const result = spawnSync(cmd, args, { cwd: root, stdio: 'inherit', ...options });
  if (result.status !== 0) throw new Error(`${cmd} failed`);
}
if (process.platform !== 'darwin' || process.arch !== 'arm64') throw new Error('Python bundle currently requires Apple Silicon macOS');
const tree = pinnedStrataTree(root);
const requirements = execFileSync('git', ['show', `${tree}:terminal/requirements.txt`], {
  cwd: root, encoding: 'utf8',
});
mkdirSync(resolve(root, 'src-tauri/resources'), { recursive: true });
run('uv', ['python', 'install', '--no-bin', '3.12.16'], { env: { ...process.env, UV_PYTHON_INSTALL_DIR: install } });
const work = mkdtempSync(resolve(tmpdir(), 'soliton-strata-python-'));
try {
  const pinned = resolve(work, 'requirements.txt');
  writeFileSync(pinned, requirements);
  run('uv', ['pip', 'install', '--python', resolve(python, 'bin/python3'), '--break-system-packages', '-r', pinned]);
} finally {
  rmSync(work, { recursive: true, force: true });
}
run('uv', ['pip', 'install', '--python', resolve(python, 'bin/python3'), '--break-system-packages', 'sentencepiece==0.2.3']);
run('/usr/bin/tar', ['-czf', resolve(root, 'src-tauri/resources/python.tar.gz'), '-C', python, '.']);
