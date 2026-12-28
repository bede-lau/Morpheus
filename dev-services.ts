import { spawn, type ChildProcess } from 'node:child_process';
import { existsSync } from 'node:fs';
import { connect } from 'node:net';
import type { Plugin } from 'vite';

const PORT = 8001;
const answers = () => new Promise<boolean>(done => {
  const socket = connect({ host: '127.0.0.1', port: PORT });
  socket.once('connect', () => { socket.destroy(); done(true); }).once('error', () => done(false));
});

/** Start the small object service with the dev server, so "Swap in objects" and the tour work without a second terminal.
 *  A service that is already running is used as it is. Set MORPHEUS_NO_SERVICES=1 to start nothing. */
export function objectService(): Plugin {
  return {
    name: 'morpheus-object-service', apply: 'serve',
    async configureServer(server) {
      if (process.env.MORPHEUS_NO_SERVICES || process.env.VITEST || await answers()) return;
      const log = server.config.logger;
      const python = process.env.MORPHEUS_PYTHON ?? ['pipeline/.venv/bin/python', '.venv/bin/python'].find(p => existsSync(p)) ?? 'python3';
      const child: ChildProcess = spawn(python, ['-m', 'pipeline.object_server'], { stdio: ['ignore', 'ignore', 'pipe'] });
      let ended = false, errors = '';
      child.stderr?.on('data', data => { errors = (errors + data).slice(-2000); });
      child.once('error', error => { ended = true; errors = error.message; });
      child.once('exit', () => { ended = true; });
      const stop = () => { if (!ended) child.kill(); };
      server.httpServer?.once('close', stop);
      process.once('exit', stop);
      for (let i = 0; i < 40 && !ended; i++) {
        if (await answers()) return log.info(`  Object service started on port ${PORT} (${python})`);
        await new Promise(done => setTimeout(done, 100));
      }
      log.warn(`  Object service did not start with ${python}. Swapping still works; saving and exporting do not.\n  ${errors.trim().split('\n').at(-1) ?? ''}`);
    },
  };
}
