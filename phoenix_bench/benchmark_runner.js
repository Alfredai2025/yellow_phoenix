class BenchmarkRunner {
    constructor(testFn, options = {}) {
        this.testFn = testFn;
        this.runs = options.runs || 3;
        this.dropOutlier = options.dropOutlier !== false;
        this.onProgress = options.onProgress || (() => {});
    }
    async run() {
        const scores = [];
        for (let i = 0; i < this.runs; i++) {
            this.onProgress({ phase: 'run', current: i + 1, total: this.runs, percent: ((i + 1) / this.runs) * 100 });
            const score = await this.testFn();
            scores.push(score);
            if (i < this.runs - 1) await new Promise(r => setTimeout(r, 500));
        }
        const sorted = [...scores].sort((a, b) => b - a);  // Best first
        const finalScores = this.dropOutlier ? sorted.slice(0, -1) : sorted;  // Drop worst (lowest)
        const average = finalScores.reduce((a, b) => a + b, 0) / finalScores.length;
        return { scores, average, min: Math.min(...scores), max: Math.max(...scores), dropped: this.dropOutlier ? sorted[sorted.length - 1] : null };
    }
}

function createProgressBar(containerId) {
    const container = document.getElementById(containerId);
    container.innerHTML = `<div class="phoenix-progress"><div class="phoenix-progress-bar" style="width:0%"></div><div class="phoenix-progress-text">0%</div></div>`;
    const bar = container.querySelector('.phoenix-progress-bar');
    const text = container.querySelector('.phoenix-progress-text');
    return {
        update(percent) {
            bar.style.width = `${percent}%`;
            text.textContent = `${Math.round(percent)}%`;
            if (percent === 25 || percent === 50 || percent === 75) playSound('blip');
            if (percent === 100) playSound('success');
        }
    };
}

const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
function playSound(type) {
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    if (type === 'blip') {
        osc.type = 'square';
        osc.frequency.setValueAtTime(880, audioCtx.currentTime);
        gain.gain.setValueAtTime(0.1, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.1);
        osc.start(); osc.stop(audioCtx.currentTime + 0.1);
    } else if (type === 'success') {
        osc.type = 'square';
        osc.frequency.setValueAtTime(523, audioCtx.currentTime);
        osc.frequency.setValueAtTime(659, audioCtx.currentTime + 0.1);
        osc.frequency.setValueAtTime(784, audioCtx.currentTime + 0.2);
        gain.gain.setValueAtTime(0.1, audioCtx.currentTime);
        gain.gain.exponentialRampToValueAtTime(0.01, audioCtx.currentTime + 0.4);
        osc.start(); osc.stop(audioCtx.currentTime + 0.4);
    }
}

window.BenchmarkRunner = BenchmarkRunner;
window.createProgressBar = createProgressBar;
window.playSound = playSound;
