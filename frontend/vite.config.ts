import { defineConfig } from 'vite';

export default defineConfig(({mode})=>({
  base:mode==='pages'?'./':'/',
  define:{__GITHUB_PAGES__:mode==='pages'},
  server:{proxy:{'/api':'http://127.0.0.1:8000'}},
}));
