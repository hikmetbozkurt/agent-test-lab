import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, false, ['AGENT_TEST_LAB_', 'ECO_LAB_']);
  const labPort = Number(env.AGENT_TEST_LAB_PORT ?? env.ECO_LAB_PORT ?? 4175);
  if (!Number.isInteger(labPort) || labPort < 1 || labPort > 65535) throw new Error('Invalid AGENT_TEST_LAB_PORT');
  return {
    base: './',
    plugins: [react()],
    server: { proxy: { '/api/lab': `http://127.0.0.1:${labPort}` } },
  };
});
