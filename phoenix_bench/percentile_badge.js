/**
 * Percentile Ranking + Verdict Badge
 * Uses localStorage for offline demo. Swap to Supabase later.
 */
const USE_SUPABASE = false;  // Set true when you have URL/key
const SUPABASE_URL = 'YOUR_SUPABASE_URL';
const SUPABASE_KEY = 'YOUR_SUPABASE_ANON_KEY';

function calculatePercentile(score, allScores) {
    if (!allScores || allScores.length === 0) return 50;
    const below = allScores.filter(s => s < score).length;
    return Math.round((below / allScores.length) * 100);
}

async function getPercentile(score, deviceCategory) {
    if (USE_SUPABASE) {
        const response = await fetch(
            `${SUPABASE_URL}/rest/v1/scores?device_category=eq.${encodeURIComponent(deviceCategory)}&select=score`,
            { headers: { 'apikey': SUPABASE_KEY, 'Authorization': `Bearer ${SUPABASE_KEY}` } }
        );
        const scores = await response.json();
        const allScores = scores.map(s => s.score).sort((a, b) => a - b);
        return calculatePercentile(score, allScores);
    }

    // OFFLINE FALLBACK: seeded demo data
    const key = `phoenix_scores_${deviceCategory}`;
    let scores = JSON.parse(localStorage.getItem(key) || '[]');

    // Seed with realistic demo scores if empty
    if (scores.length === 0) {
        const demoScores = [];
        for (let i = 0; i < 500; i++) {
            // Normal distribution around 5500, std 1500
            demoScores.push(Math.round(5500 + (Math.random() - 0.5) * 3000));
        }
        scores = demoScores;
        localStorage.setItem(key, JSON.stringify(scores));
    }

    return calculatePercentile(score, scores);
}

async function saveScore(score, deviceCategory) {
    const key = `phoenix_scores_${deviceCategory}`;
    const scores = JSON.parse(localStorage.getItem(key) || '[]');
    scores.push(score);
    localStorage.setItem(key, JSON.stringify(scores));
}

function getVerdictBadge(score, percentile) {
    if (score > 5000 && percentile > 90) return { text: "PHOENIX", color: "#ff6b00", icon: "🔥" };
    if (score > 3000 && percentile > 75) return { text: "BLAZING", color: "#ff9500", icon: "⚡" };
    if (score > 1500 && percentile > 50) return { text: "FAST", color: "#ffd60a", icon: "🚀" };
    if (score > 500) return { text: "SOLID", color: "#30d158", icon: "✓" };
    return { text: "NEEDS WORK", color: "#ff453a", icon: "⚠" };
}

function generateBadgeSVG(score, badge, color) {
    return `<svg width="200" height="60" xmlns="http://www.w3.org/2000/svg">
        <rect width="200" height="60" rx="10" fill="${color}"/>
        <text x="100" y="25" text-anchor="middle" font-family="Arial" font-size="14" font-weight="bold" fill="white">PHOENIX BENCH</text>
        <text x="100" y="45" text-anchor="middle" font-family="Arial" font-size="18" font-weight="bold" fill="white">${badge} — ${score}</text>
    </svg>`;
}

window.calculatePercentile = calculatePercentile;
window.getPercentile = getPercentile;
window.saveScore = saveScore;
window.getVerdictBadge = getVerdictBadge;
window.generateBadgeSVG = generateBadgeSVG;
