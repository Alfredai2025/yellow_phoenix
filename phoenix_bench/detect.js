/**
 * Phoenix Bench — Hardware Auto-Detect
 */

const Detect = {
  data: {},

  run() {
    this.data = {
      timestamp: Date.now(),
      ua: navigator.userAgent,
      cores: navigator.hardwareConcurrency || 'unknown',
      ram: navigator.deviceMemory || 'unknown',
      screen: `${window.screen.width}x${window.screen.height}`,
      dpr: window.devicePixelRatio || 1,
      touch: 'ontouchstart' in window,
      language: navigator.language,
      platform: navigator.platform,
      online: navigator.onLine,
    };
    this.detectGPU();
    this.detectConnection();
    this.scoreDevice();
    return this.data;
  },

  detectGPU() {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
    if (!gl) { this.data.gpuTier = 0; return; }
    const dbg = gl.getExtension('WEBGL_debug_renderer_info');
    if (dbg) {
      this.data.gpuVendor = gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL);
      this.data.gpuRenderer = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL);
    }
    const r = (this.data.gpuRenderer || '').toLowerCase();
    if (r.includes('apple') || r.includes('nvidia') || r.includes('amd')) this.data.gpuTier = 3;
    else if (r.includes('intel')) this.data.gpuTier = 2;
    else this.data.gpuTier = 1;
  },

  detectConnection() {
    const c = navigator.connection || navigator.mozConnection || navigator.webkitConnection;
    if (c) {
      this.data.downlink = c.downlink;
      this.data.effectiveType = c.effectiveType;
      this.data.saveData = c.saveData;
    }
  },

  scoreDevice() {
    let score = 0;
    const cores = parseInt(this.data.cores) || 2;
    const ram = parseInt(this.data.ram) || 2;
    score += Math.min(cores * 8, 40);
    score += Math.min(ram * 5, 30);
    score += (this.data.gpuTier || 1) * 10;
    this.data.phoenixScore = Math.min(100, Math.round(score));
    this.data.tier = this.tierFromScore(this.data.phoenixScore);
  },

  tierFromScore(score) {
    if (score >= 85) return { name: 'Phoenix', color: '#ff6b35', icon: '🔥' };
    if (score >= 65) return { name: 'Gold', color: '#ffd700', icon: '🥇' };
    if (score >= 45) return { name: 'Silver', color: '#c0c0c0', icon: '🥈' };
    if (score >= 25) return { name: 'Bronze', color: '#cd7f32', icon: '🥉' };
    return { name: 'Coal', color: '#4a4a4a', icon: '⚫' };
  },
};

if (typeof window !== 'undefined') window.PhoenixDetect = Detect;
export default Detect;
