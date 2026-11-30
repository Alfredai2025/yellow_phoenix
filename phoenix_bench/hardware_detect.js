/**
 * Hardware Auto-Detect for Phoenix Bench
 */
async function detectHardware() {
    const hw = {
        device: "Unknown",
        cpu: "Unknown",
        cores: navigator.hardwareConcurrency || "Unknown",
        memory: navigator.deviceMemory || "Unknown",
        gpu: "Unknown",
        os: navigator.platform,
        cpu_cores: navigator.hardwareConcurrency || 'unknown',
        ram_gb: navigator.deviceMemory || 'unknown',
        platform: navigator.platform,
        user_agent: navigator.userAgent,
        screen: `${window.screen.width}x${window.screen.height}`,
        touch: 'ontouchstart' in window,
    };

    // Detect GPU via WebGPU first, then WebGL
    try {
        const adapter = await navigator.gpu?.requestAdapter();
        if (adapter) {
            const info = await adapter.requestAdapterInfo();
            hw.gpu = info.description || info.vendor || 'WebGPU-capable';
        }
    } catch (e) {}

    if (hw.gpu === 'Unknown' || hw.gpu === 'unknown') {
        try {
            const canvas = document.createElement('canvas');
            const gl = canvas.getContext('webgl') || canvas.getContext('experimental-webgl');
            const debugInfo = gl && gl.getExtension('WEBGL_debug_renderer_info');
            if (debugInfo) {
                hw.gpu = gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL);
            }
        } catch (e) {}
    }

    // Detect device category
    const ua = navigator.userAgent.toLowerCase();
    if (/iphone|ipad|ipod/.test(ua)) hw.device = "iOS";
    else if (/android/.test(ua)) hw.device = "Android";
    else if (/windows/.test(ua)) hw.device = "Windows";
    else if (/macintosh|mac os/.test(ua)) hw.device = "Mac";
    else if (/linux/.test(ua)) hw.device = "Linux";

    // CPU brand guess
    if (/intel/.test(ua)) hw.cpu = "Intel";
    else if (/amd/.test(ua)) hw.cpu = "AMD";
    else if (/apple/.test(ua)) hw.cpu = "Apple Silicon";

    hw.category = classifyDevice(hw);
    return hw;
}

function classifyDevice(hw) {
    const ua = hw.user_agent.toLowerCase();
    if (/iphone|ipad|android.*mobile/.test(ua)) return 'Mobile';
    if (/android/.test(ua)) return 'Tablet';
    if (/macintosh|mac os/.test(ua)) return hw.touch ? 'Tablet' : 'Desktop (Mac)';
    if (/windows/.test(ua)) return 'Desktop (Windows)';
    if (/linux/.test(ua)) return 'Desktop (Linux)';
    return 'Unknown';
}

window.detectHardware = detectHardware;
window.classifyDevice = classifyDevice;
