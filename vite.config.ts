import { defineConfig } from 'vitest/config';

export default defineConfig({
  // Relative base so the static bundle can be hosted from any sub-path.
  base: './',
  build: {
    target: 'es2022',
  },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
  },
});
