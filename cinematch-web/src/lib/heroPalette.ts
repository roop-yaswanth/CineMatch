/**
 * Dominant-colour extraction for the hero's ambient underglow.
 *
 * Samples a small TMDB rendition (w300, ~15-20 KB; TMDB's CDN sends
 * `Access-Control-Allow-Origin: *`, so the canvas stays untainted), shrinks
 * it to a 48×27 grid and buckets pixels by hue. Weighting favours saturated
 * mid-tones, so a mostly-black frame with a red poster light still reads red,
 * and near-black / near-white pixels never win. Results are cached per URL.
 */

export interface HeroPalette {
  /** Dominant hue, normalised to a glow-friendly saturation/lightness. */
  primary: [number, number, number];
  /** A second, clearly different hue when the frame has one, else a shifted primary. */
  secondary: [number, number, number];
}

const cache = new Map<string, Promise<HeroPalette | null>>();
const W = 48;
const H = 27;
const BINS = 12; // 30° hue buckets

function rgbToHsl(r: number, g: number, b: number): [number, number, number] {
  r /= 255; g /= 255; b /= 255;
  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const l = (max + min) / 2;
  if (max === min) return [0, 0, l];
  const d = max - min;
  const s = l > 0.5 ? d / (2 - max - min) : d / (max + min);
  let h: number;
  if (max === r) h = (g - b) / d + (g < b ? 6 : 0);
  else if (max === g) h = (b - r) / d + 2;
  else h = (r - g) / d + 4;
  return [h * 60, s, l];
}

function hslToRgb(h: number, s: number, l: number): [number, number, number] {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  const [r, g, b] =
    h < 60 ? [c, x, 0] : h < 120 ? [x, c, 0] : h < 180 ? [0, c, x] :
    h < 240 ? [0, x, c] : h < 300 ? [x, 0, c] : [c, 0, x];
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
}

/** Clamp to a glow that tints without shouting, whatever the source. */
function glowColor(h: number, s: number): [number, number, number] {
  return hslToRgb(h, Math.min(0.85, Math.max(0.45, s)), 0.5);
}

function extract(data: Uint8ClampedArray): HeroPalette | null {
  const weight = new Float64Array(BINS);
  const sumX = new Float64Array(BINS); // hue as a unit vector — averages across 0°/360°
  const sumY = new Float64Array(BINS);
  const sumS = new Float64Array(BINS);
  let total = 0;

  for (let i = 0; i < data.length; i += 4) {
    const [h, s, l] = rgbToHsl(data[i], data[i + 1], data[i + 2]);
    if (l < 0.1 || l > 0.92 || s < 0.12) continue;
    const w = s * s * (1 - Math.abs(l - 0.5) * 1.4);
    if (w <= 0) continue;
    const bin = Math.floor(h / (360 / BINS)) % BINS;
    const rad = (h * Math.PI) / 180;
    weight[bin] += w;
    sumX[bin] += Math.cos(rad) * w;
    sumY[bin] += Math.sin(rad) * w;
    sumS[bin] += s * w;
    total += w;
  }
  // Essentially greyscale (noir, desaturated grade): no tint beats a wrong one.
  if (total < 1.5) return null;

  const order = Array.from({ length: BINS }, (_, i) => i).sort((a, b) => weight[b] - weight[a]);
  const hueOf = (bin: number) => ((Math.atan2(sumY[bin], sumX[bin]) * 180) / Math.PI + 360) % 360;
  const satOf = (bin: number) => sumS[bin] / weight[bin];

  const top = order[0];
  const primary = glowColor(hueOf(top), satOf(top));
  const circular = (a: number, b: number) => Math.min(Math.abs(a - b), BINS - Math.abs(a - b));
  const second = order.find((b) => b !== top && weight[b] >= weight[top] * 0.25 && circular(b, top) >= 2);
  const secondary = second !== undefined
    ? glowColor(hueOf(second), satOf(second))
    : glowColor((hueOf(top) + 28) % 360, satOf(top) * 0.8);
  return { primary, secondary };
}

export function heroPalette(src: string): Promise<HeroPalette | null> {
  const hit = cache.get(src);
  if (hit) return hit;
  const p = new Promise<HeroPalette | null>((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.decoding = "async";
    img.onload = () => {
      try {
        const canvas = document.createElement("canvas");
        canvas.width = W;
        canvas.height = H;
        const ctx = canvas.getContext("2d", { willReadFrequently: true });
        if (!ctx) return resolve(null);
        ctx.drawImage(img, 0, 0, W, H);
        resolve(extract(ctx.getImageData(0, 0, W, H).data));
      } catch {
        resolve(null); // tainted canvas / decode failure: just no tint
      }
    };
    img.onerror = () => resolve(null);
    img.src = src;
  });
  cache.set(src, p);
  return p;
}

/** Smallest TMDB rendition worth sampling for a given artwork URL. */
export function paletteSourceFor(url: string | null | undefined): string | null {
  if (!url || !url.includes("image.tmdb.org/t/p/")) return null;
  return url.replace(/\/t\/p\/[^/]+\//, "/t/p/w300/");
}
