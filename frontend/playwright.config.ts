import { defineConfig } from '@playwright/test';
export default defineConfig({
  testDir:'./browser',
  workers:1,
  use:{baseURL:process.env.ANALYTICS_URL ?? 'http://127.0.0.1:8000',browserName:'chromium'},
});
