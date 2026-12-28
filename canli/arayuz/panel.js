"use strict";
const $ = (s) => document.querySelector(s);
const bekle = (ms) => new Promise((r) => setTimeout(r, ms));
const json = (u) => fetch(u).then((r) => r.json());
const sayi = (v, n = 1) => v.toLocaleString("tr-TR", { minimumFractionDigits: n, maximumFractionDigits: n });
const yuzde = (v) => "%" + Math.round(100 * v);
const buyut = (s) => s.charAt(0).toLocaleUpperCase("tr") + s.slice(1);
const RENK = ["#1d6fb0", "#f07a2b", "#a3246b"];
const ACIK = ["#8ec5e8", "#ffb27a", "#f59ac6"]; // koyu görüntü üstünde
let sabit = { durumlar: [], ifadeler: [], modeller: {} };
let gizle = false, etiket = true, sonNo = 0;

/* Sekmeler */
const sekmeler = [...document.querySelectorAll("[role=tab]")];
function ac(id) {
  for (const s of sekmeler) {
    const secili = s.getAttribute("aria-controls") === id;
    s.setAttribute("aria-selected", secili);
    s.tabIndex = secili ? 0 : -1;
    $("#" + s.getAttribute("aria-controls")).hidden = !secili;
  }
  history.replaceState(null, "", "#/" + id);
  if (id === "sensor") sensorCiz();
  if (id === "canli") { zamanCiz(); senaryoAl(); }
  if (id === "sinif") { klimaCiz(); sinifAl(); }
  if (id === "senaryo") { senCiz(); senaryoAl(); }
}
sekmeler.forEach((s, i) => {
  s.onclick = () => ac(s.getAttribute("aria-controls"));
  s.onkeydown = (e) => {
    const y = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (y) { const h = sekmeler[(i + y + sekmeler.length) % sekmeler.length]; h.focus(); h.click(); }
  };
});

function hal(tur, yazi) {
  const h = $("#hal");
  if (h.textContent !== yazi) h.textContent = yazi;
  h.dataset.hal = tur;
}

/* Görüntü: kare ve ölçümler aynı yanıttan gelir */
const tuval = $("#goruntu"), c = tuval.getContext("2d");
const ufak = document.createElement("canvas"), uc = ufak.getContext("2d");

function mozaik(resim, k, x, y, o) {
  const [a, b, d, e] = k.yuz_kutu ?? [k.kutu[0], k.kutu[1], k.kutu[2], k.kutu[1] + (k.kutu[3] - k.kutu[1]) * 0.45];
  const g = (d - a) * 0.18, h = (e - b) * 0.25;
  const sx = Math.max(0, a - g) * resim.width, sy = Math.max(0, b - h) * resim.height;
  const sg = Math.min(resim.width, (d + g) * resim.width) - sx, sh = Math.min(resim.height, (e + h) * resim.height) - sy;
  if (sg < 2 || sh < 2) return;
  ufak.width = 8; ufak.height = 9;
  uc.drawImage(resim, sx, sy, sg, sh, 0, 0, 8, 9);
  c.imageSmoothingEnabled = false;
  c.drawImage(ufak, x + sx * o, y + sy * o, sg * o, sh * o);
  c.imageSmoothingEnabled = true;
}

function ciz(resim, b) {
  const p = devicePixelRatio || 1, G = tuval.clientWidth, H = tuval.clientHeight;
  if (!G || !H) return;
  if (tuval.width !== Math.round(G * p) || tuval.height !== Math.round(H * p)) { tuval.width = Math.round(G * p); tuval.height = Math.round(H * p); }
  c.setTransform(p, 0, 0, p, 0, 0);
  c.clearRect(0, 0, G, H);
  const o = Math.min(G / resim.width, H / resim.height), g = resim.width * o, h = resim.height * o, x = (G - g) / 2, y = (H - h) / 2;
  c.drawImage(resim, x, y, g, h);
  if (gizle) for (const k of b.kisiler) mozaik(resim, k, x, y, o);
  for (const k of b.kisiler) {
    const [a, u, s, t] = [x + k.kutu[0] * g, y + k.kutu[1] * h, x + k.kutu[2] * g, y + k.kutu[3] * h];
    const r = k.durum === null ? "#dce6e0" : ACIK[k.durum], uz = Math.min(26, (s - a) / 4, (t - u) / 4);
    c.lineWidth = 3; c.strokeStyle = r; c.lineCap = "round"; c.beginPath();
    for (const [X, Y, dx, dy] of [[a, u, 1, 1], [s, u, -1, 1], [a, t, 1, -1], [s, t, -1, -1]]) { c.moveTo(X + dx * uz, Y); c.lineTo(X, Y); c.lineTo(X, Y + dy * uz); }
    c.stroke();
    if (!etiket) continue;
    const ad = k.durum !== null ? buyut(sabit.durumlar[k.durum]) : k.yuz ? "Ölçülüyor" : "Yüz okunamıyor";
    const m = k.ifade ? k.ifade.indexOf(Math.max(...k.ifade)) : -1;
    const alt = [m >= 0 ? sabit.ifadeler[m] : null, k.neden && k.durum === 1 ? k.neden : k.yorgun !== null ? "yorgunluk " + yuzde(k.yorgun) : k.bekleme || null].filter(Boolean).join(" · ");
    c.font = "650 16px Hanken, sans-serif";
    const w1 = c.measureText(ad).width;
    c.font = "500 14px Hanken, sans-serif";
    const w = Math.max(w1, alt ? c.measureText(alt).width : 0) + 32, yk = alt ? 48 : 30;
    const lx = Math.max(x + 4, Math.min(a + 6, x + g - w - 4)), ly = Math.max(y + 4, Math.min(t - yk - 6, y + h - yk - 4));
    c.fillStyle = "rgba(19,32,27,.86)"; c.beginPath(); c.roundRect(lx, ly, w, yk, 6); c.fill();
    c.fillStyle = r; c.beginPath(); c.arc(lx + 13, ly + 15, 5, 0, 7); c.fill();
    c.fillStyle = "#fff"; c.textBaseline = "middle"; c.font = "650 16px Hanken, sans-serif"; c.fillText(ad, lx + 24, ly + 16);
    if (alt) { c.fillStyle = "#dce6e0"; c.font = "500 14px Hanken, sans-serif"; c.fillText(alt, lx + 24, ly + 35); }
  }
}

/* Sağ sütun */
const satir = (ad, renk) => `<div><span>${ad}</span><i${renk ? ` style="--r:${renk}"` : ""}></i><b>–</b></div>`;
function doldur(kok, d, oran) {
  [...kok.children].forEach((s, i) => {
    s.children[1].style.setProperty("--p", oran ? 100 * d[i] + "%" : "0%");
    s.children[2].textContent = oran ? yuzde(d[i]) : "–";
  });
}
let ozetSon = -1e9;
function ozetle(b) {
  if (performance.now() - ozetSon < 400) return; // rakamlar okunabilsin
  ozetSon = performance.now();
  const yuz = b.kisiler.filter((k) => k.yuz), olcum = b.kisiler.filter((k) => k.durum !== null), yor = yuz.filter((k) => k.yorgun !== null);
  $("#kisi").textContent = b.sayi;
  $("#okunan").textContent = yuz.length;
  $("#yorgun").textContent = yor.length ? yuzde(yor.reduce((t, k) => t + k.yorgun, 0) / yor.length) : "–";
  const say = sabit.durumlar.map((_, i) => olcum.filter((k) => k.durum === i).length), n = olcum.length;
  doldur($("#durumlar"), say.map((v) => v / (n || 1)), n);
  doldur($("#ifadeler"), sabit.ifadeler.map((_, i) => yuz.reduce((t, k) => t + k.ifade[i], 0) / (yuz.length || 1)), yuz.length);
  const m = say.indexOf(Math.max(...say));
  $("#ozet").dataset.durum = n ? m : "";
  $("#ozet-ust").textContent = n > 1 ? "Sınıfın durumu" : n ? "Kişinin durumu" : "Sınıfın durumu";
  $("#ozet-ana").textContent = !n ? (b.sayi ? "Ölçülüyor" : "Kimse görünmüyor") : n === 1 ? buyut(sabit.durumlar[m]) : `${yuzde(say[m] / n)} ${sabit.durumlar[m]}`;
  const los = yuz.filter((k) => k.bekleme.startsWith("ışık")).length, bekleyen = yuz.filter((k) => k.bekleme), tek = n === 1 ? olcum[0] : null;
  $("#ozet-alt").textContent = tek?.neden && m === 1 ? "Neden: " + tek.neden : los ? (b.sayi === 1 ? "Işık yetersiz" : `${los} kişide ışık yetersiz`) + ": göz kırpmalar seçilemediği için uykululuk söylenmiyor." : bekleyen.length ? (b.sayi === 1 ? "Kişinin normali öğreniliyor: " + bekleyen[0].bekleme.split(", ")[1] + ". Uykululuk ondan sonra söylenir." : `${bekleyen.length} kişinin normali öğreniliyor; uykululukları sonra söylenir.`) : n ? `Durumu ölçülen: ${n} / ${b.sayi} kişi` : b.sayi ? "Durum için yaklaşık 15 saniye yüz ölçümü gerekir." : "Kameranın önüne biri geçince ölçüm başlar.";
  const ms = Object.entries(b.ms).map(([k, v]) => `${k} ${sayi(v, 0)} ms`).join(" · ");
  $("#sistem").textContent = `Görüntü kaydedilmez, bu bilgisayardan çıkmaz. Kişi bulma: ${sabit.modeller.kisi} · İfade: ${sabit.modeller.duygu}${ms ? " · Süreler: " + ms : ""}`;
}

async function akis() {
  for (;;) {
    if (document.hidden) { await bekle(500); continue; }
    try {
      const y = await fetch("/kare?son=" + sonNo);
      if (y.status === 204) { hal("bekle", "Görüntü bekleniyor"); continue; }
      if (!y.ok) throw new Error(y.status);
      const v = await y.arrayBuffer(), n = new DataView(v).getUint32(0);
      const b = JSON.parse(new TextDecoder().decode(new Uint8Array(v, 4, n)));
      if (!sabit.durumlar.length || b.no < sonNo) await baslat(); // program yeniden başlatıldı
      sonNo = b.no;
      const resim = await createImageBitmap(new Blob([new Uint8Array(v, 4 + n)], { type: "image/jpeg" }));
      $("#bos").hidden = true;
      ciz(resim, b); resim.close(); ozetle(b);
      hal("canli", `Canlı, ${sayi(b.fps, 0)} kare/sn`);
    } catch (e) {
      hal("yok", "Bağlantı yok, program kapalı olabilir");
      sonNo = 0;
      await bekle(1500);
    }
  }
}

/* Zaman çizelgesi */
let gecmis = [], aralik = 10;
function zamanCiz() {
  const s = $("#zaman"), G = s.clientWidth, H = s.clientHeight, sol = 44, alt = 22, ust = 6;
  if (!G) return;
  s.setAttribute("viewBox", `0 0 ${G} ${H}`);
  const son = Date.now() / 1000, bas = son - aralik * 60, h = H - alt - ust, w = G - sol;
  let o = [0, 0.5, 1].map((v) => `<line x1="${sol}" x2="${G}" y1="${ust + h * (1 - v)}" y2="${ust + h * (1 - v)}" stroke="#d3dad0"/><text x="${sol - 8}" y="${ust + h * (1 - v) + 4}" text-anchor="end">${yuzde(v)}</text>`).join("");
  const n = Math.min(aralik * 6, Math.floor(w / 4)), kova = Array.from({ length: n }, () => []);
  for (const g of gecmis) if (g.durum && g.z >= bas) kova[Math.min(n - 1, Math.floor(((g.z - bas) / (son - bas)) * n))]?.push(g.durum);
  kova.forEach((k, i) => {
    let y = ust + h;
    if (k.length) RENK.forEach((r, j) => {
      const v = (k.reduce((t, d) => t + d[j], 0) / k.length) * h;
      y -= v;
      if (v > 0.5) o += `<rect x="${sol + (i * w) / n}" y="${y}" width="${w / n + 0.4}" height="${v}" fill="${r}"/>`;
    });
  });
  for (const f of [0, 0.5, 1]) o += `<text x="${sol + w * f}" y="${H - 4}" text-anchor="${["start", "middle", "end"][f * 2]}">${f === 1 ? "şimdi" : Math.round(aralik * (1 - f)) + " dk önce"}</text>`;
  if (!kova.some((k) => k.length)) o += `<text x="${sol + w / 2}" y="${ust + h / 2 - 8}" text-anchor="middle">Durum ölçülmeye başlayınca burada görünür.</text>`;
  s.innerHTML = o;
}
async function gecmisAl() {
  try { gecmis = await json("/gecmis"); } catch { /* üstteki durum yazısı söylüyor */ }
  if (!$("#canli").hidden) zamanCiz();
}
$("#aralik").onclick = (e) => {
  if (!e.target.dataset.dk) return;
  aralik = +e.target.dataset.dk;
  for (const d of $("#aralik").children) d.setAttribute("aria-pressed", d === e.target);
  zamanCiz();
};

/* Araçlar */
$("#gizle").onclick = (e) => { gizle = !gizle; e.target.setAttribute("aria-pressed", gizle); };
$("#etiket").onclick = (e) => { etiket = !etiket; e.target.setAttribute("aria-pressed", etiket); };
$("#tam").onclick = () => (document.fullscreenElement ? document.exitFullscreen() : $("#sahne").requestFullscreen());

/* Sensörden kişi sayısı */
const ODA = { 1: "Derslik", 2: "Çalışma alanı 1", 3: "Çalışma alanı 2" };
let sensor = [], gunVeri = [], oynuyor = null;
const saatYaz = (dk) => `${String(Math.floor(dk / 60)).padStart(2, "0")}:${String(Math.round(dk % 60)).padStart(2, "0")}`;
function gunler() {
  const g = [...new Set(sensor.filter((s) => s.oda === +$("#oda").value).map((s) => s.gun))].sort((a, b) => a - b);
  $("#gun").innerHTML = g.map((v, i) => `<option value="${v}">${i + 1}. gün</option>`).join("");
  gunSec();
}
function gunSec() {
  gunVeri = sensor.filter((s) => s.oda === +$("#oda").value && s.gun === +$("#gun").value).map((s) => ({ ...s, tahmin: Math.max(0, s.tahmin) })).sort((a, b) => a.dk - b.dk);
  const enCok = gunVeri.reduce((m, s, i) => (s.kisi > gunVeri[m].kisi ? i : m), 0);
  $("#kaydir").max = Math.max(0, gunVeri.length - 1);
  $("#kaydir").value = enCok;
  sensorCiz();
}
function sensorCiz() {
  const s = $("#gunluk"), G = s.clientWidth, H = s.clientHeight;
  if (!G || !gunVeri.length) return;
  s.setAttribute("viewBox", `0 0 ${G} ${H}`);
  const sol = 40, alt = 28, ust = 30, w = G - sol - 8, h = H - alt - ust, i = +$("#kaydir").value, su = gunVeri[i];
  const bas = Math.floor(gunVeri[0].dk / 60) * 60, son = Math.ceil(gunVeri.at(-1).dk / 60) * 60;
  const adim = [1, 2, 5, 10, 20, 50].find((a) => Math.max(...gunVeri.map((d) => Math.max(d.kisi, d.tahmin))) / a <= 5) ?? 100;
  const tepe = adim * Math.max(1, Math.ceil(Math.max(...gunVeri.map((d) => Math.max(d.kisi, d.tahmin))) / adim));
  const X = (dk) => sol + (w * (dk - bas)) / (son - bas || 1), Y = (v) => ust + h * (1 - v / tepe);
  const yol = (a) => gunVeri.map((d, j) => `${j && d.dk - gunVeri[j - 1].dk <= 30 ? "L" : "M"}${X(d.dk).toFixed(1)} ${Y(d[a]).toFixed(1)}`).join("");
  let o = "";
  for (let v = 0; v <= tepe; v += adim) o += `<line x1="${sol}" x2="${G - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="#d3dad0"/><text x="${sol - 8}" y="${Y(v) + 4}" text-anchor="end">${v}</text>`;
  const aralikSaat = Math.max(1, Math.ceil((son - bas) / 60 / Math.max(2, Math.floor(w / 80))));
  for (let d = bas; d <= son; d += aralikSaat * 60) o += `<text x="${X(d)}" y="${H - 6}" text-anchor="middle">${saatYaz(d)}</text>`;
  o += `<line x1="${X(su.dk)}" x2="${X(su.dk)}" y1="${ust}" y2="${ust + h}" stroke="#13201b"/>`;
  o += `<path d="${yol("kisi")}" fill="none" stroke="#f07a2b" stroke-width="2.5"/><path d="${yol("tahmin")}" fill="none" stroke="#1d6fb0" stroke-width="2.5"/>`;
  o += `<circle cx="${X(su.dk)}" cy="${Y(su.kisi)}" r="5.5" fill="#f07a2b" stroke="#eef1ea" stroke-width="2"/><circle cx="${X(su.dk)}" cy="${Y(su.tahmin)}" r="5.5" fill="#1d6fb0" stroke="#eef1ea" stroke-width="2"/>`;
  o += `<text x="${sol}" y="14">Kişi sayısı</text>`;
  s.innerHTML = o;
  $("#saat").textContent = saatYaz(su.dk);
  $("#r-kamera").textContent = Math.round(su.kisi);
  $("#r-tahmin").textContent = Math.round(su.tahmin);
  $("#r-hata").textContent = sayi(gunVeri.reduce((t, d) => t + Math.abs(d.kisi - d.tahmin), 0) / gunVeri.length);
}
function durdur() { clearInterval(oynuyor); oynuyor = null; $("#oynat").textContent = "Günü oynat"; $("#oynat").setAttribute("aria-pressed", false); }
$("#oda").onchange = () => { durdur(); gunler(); };
$("#gun").onchange = () => { durdur(); gunSec(); };
$("#kaydir").oninput = () => { durdur(); sensorCiz(); };
$("#oynat").onclick = () => {
  if (oynuyor) return durdur();
  const k = $("#kaydir");
  if (+k.value >= +k.max) k.value = 0;
  $("#oynat").textContent = "Durdur"; $("#oynat").setAttribute("aria-pressed", true);
  oynuyor = setInterval(() => { k.value = +k.value + 1; sensorCiz(); if (+k.value >= +k.max) durdur(); }, 120);
};

/* Klima ve sınıf durumu */
const GENEL = { full_warming: "Dolu, hızla ısınan", full_mild: "Dolu, ılık gün", full_cool: "Dolu, serin gün", empty_mild: "Boş, ılık gün", empty_cool: "Boş, serin gün", empty_cold: "Boş ve soğuk", empty_cooling: "Boş, soğuyan kış günü" };
const KLIMA = { on: "Açık", off: "Kapalı", uncertain: "Kararsız" };
const ARIZA = { jump: "Ani sıçrama", stuck: "1 saattir aynı değer", mismatch: "Diğer sensörlerle uyumsuz" };
const EKSIK = { temp: "Sol düğümün sıcaklığı", hum: "nem", backup: "Orta ya da Sağ düğümün sıcaklığı", people: "kişi sayısı", weather: "dış hava (SINIF_KONUM)" };
function sinifYaz(d) {
  const k = (ad, v, alt) => `<div><span>${ad}</span><b>${v}</b><small>${alt ?? ""}</small></div>`;
  if (!d) return "<p>Sınıfta sensör bağlı değil; canlı sonuç yok. Modellerin gerçek bir derslikteki sonucu aşağıda.</p>";
  if (!d.ready) return `<p>Canlı sonuç için son 70 dakikanın ölçümü gerekir. Eksik: ${d.missing.map((e) => EKSIK[e] ?? e).join(", ")}. Toplanan: ${d.steps.have * 10} / ${d.steps.need * 10} dakika.</p>`;
  const a = d.ac, yok = "Sıcaklık sensörü arızalı";
  return k("Klima (canlı)", a ? KLIMA[a.state] : "Söylenemez", a ? `Açık olma olasılığı ${yuzde(Math.min(0.99, Math.max(0.01, a.p)))}` : yok) +
    k("Sıcaklık sensörü", d.sensor.ok ? "Sağlam" : "Arızalı", ARIZA[d.sensor.fault] ?? "") + k("Genel durum", GENEL[d.room] ?? "Söylenemez", d.room ? "" : yok) +
    `<p>Sınıf ${sayi(d.temp)} °C, dışarısı ${sayi(d.outTemp)} °C, ${d.people} kişi.${d.inHours ? "" : " Modeller hafta içi 08.00–18.00 için eğitildi; bu saatte sonuç güvenilir değildir."}</p>`;
}
async function sinifAl() {
  if ($("#sinif").hidden) return;
  try { const y = sinifYaz(await json("/sinif")), e = $("#sinif-simdi"); if (e.dataset.son !== y) { e.innerHTML = y; e.dataset.son = y; } } catch { /* üstteki durum yazısı söylüyor */ }
}
let klima = [], klimaGun = [], koynuyor = null;
const karar = (p) => (p > 0.65 ? "Açık" : p < 0.35 ? "Kapalı" : "Kararsız");
function klimaSec() {
  klimaGun = klima.filter((s) => s.gun === $("#kgun").value);
  $("#kkaydir").max = Math.max(0, klimaGun.length - 1);
  $("#kkaydir").value = Math.max(0, klimaGun.findIndex((s) => s.klima));
  klimaCiz();
}
function klimaCiz() {
  const s = $("#kgunluk"), G = s.clientWidth, H = s.clientHeight;
  if (!G || !klimaGun.length) return;
  s.setAttribute("viewBox", `0 0 ${G} ${H}`);
  const sol = 118, w = G - sol - 8, ust = 104, h = H - 28 - ust, su = klimaGun[+$("#kkaydir").value], tepe = Math.max(10, Math.ceil(Math.max(...klimaGun.map((d) => d.kisi)) / 10) * 10);
  const X = (dk) => sol + (w * (dk - 480)) / 600, Y = (v) => ust + h * (1 - v / tepe), b = w / 60;
  let o = `<text x="${sol - 12}" y="25" text-anchor="end">Klima paneli</text><text x="${sol - 12}" y="61" text-anchor="end">Model</text><text x="${sol - 12}" y="${ust + 5}" text-anchor="end">Kişi: ${tepe}</text><text x="${sol - 12}" y="${Y(0) + 4}" text-anchor="end">0</text>`;
  for (const d of klimaGun) {
    o += `<rect x="${X(d.dk)}" y="8" width="${b + 0.4}" height="26" fill="${d.klima ? "#f07a2b" : "#dde3da"}"/><rect x="${X(d.dk)}" y="44" width="${b + 0.4}" height="26" fill="${{ Açık: "#1d6fb0", Kapalı: "#dde3da", Kararsız: "#9fbdd3" }[karar(d.olasilik)]}"/>`;
    if (d.kisi) o += `<rect x="${X(d.dk)}" y="${Y(d.kisi)}" width="${b + 0.4}" height="${Y(0) - Y(d.kisi)}" fill="#9aa99f"/>`;
  }
  o += `<line x1="${sol}" x2="${G - 8}" y1="${Y(0)}" y2="${Y(0)}" stroke="#9aa99f"/>`;
  for (let d = 480; d <= 1080; d += G < 700 ? 200 : 60) o += `<text x="${X(d)}" y="${H - 6}" text-anchor="${d === 1080 ? "end" : "middle"}">${saatYaz(d)}</text>`;
  s.innerHTML = o + `<line x1="${X(su.dk) + b / 2}" x2="${X(su.dk) + b / 2}" y1="2" y2="${Y(0)}" stroke="#13201b" stroke-width="2"/>`;
  $("#k-saat").textContent = saatYaz(su.dk);
  $("#k-kisi").textContent = su.kisi;
  $("#k-gercek").textContent = su.klima ? "Açık" : "Kapalı";
  $("#k-tahmin").textContent = karar(su.olasilik);
  $("#k-alt").textContent = `Genel durum: ${su.genel}. Sınıf ${sayi(su.sicaklik)} °C, dışarısı ${sayi(su.dis)} °C. Klimanın açık olma olasılığı ${yuzde(Math.min(0.99, Math.max(0.01, su.olasilik)))}.`;
}
function kdurdur() { clearInterval(koynuyor); koynuyor = null; $("#koynat").textContent = "Günü oynat"; $("#koynat").setAttribute("aria-pressed", false); }
$("#kgun").onchange = () => { kdurdur(); klimaSec(); };
$("#kkaydir").oninput = () => { kdurdur(); klimaCiz(); };
$("#koynat").onclick = () => {
  if (koynuyor) return kdurdur();
  const k = $("#kkaydir");
  if (+k.value >= +k.max) k.value = 0;
  $("#koynat").textContent = "Durdur"; $("#koynat").setAttribute("aria-pressed", true);
  koynuyor = setInterval(() => { k.value = +k.value + 1; klimaCiz(); if (+k.value >= +k.max) kdurdur(); }, 250);
};

/* Sınıf ortamı senaryoları: ortam senaryodan, insanlar canlı kameradan. Canlı ve Senaryolar sekmeleri aynı anı gösterir. */
const GIRDI = { kisi: ["Kişi sayısı", "kişi", 0], sicaklik: ["Sınıf sıcaklığı", "°C", 1], sicaklik_orta: ["Orta sensör", "°C", 1], sicaklik_sag: ["Sağ sensör", "°C", 1], nem: ["Nem", "%", 0], dis_sicaklik: ["Dış sıcaklık", "°C", 1], dis_nem: ["Dış nem", "%", 0], co2: ["CO₂", "ppm", 0], isik: ["Işık", "lüks", 0], havalandirma: ["Havalandırma açıklığı", "%", 0] };
const KLIMA_SOZ = { acik: "Açık", kapali: "Kapalı", kararsiz: "Kararsız" };
const ARIZA_SOZ = { saglam: "Sağlam", sicrama: "Arızalı: ani sıçrama", sabit: "Arızalı: 1 saattir aynı değer", uyumsuz: "Arızalı: diğerleriyle uyumsuz" };
const kacis = (v) => String(v).replace(/[&<>"]/g, (k) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[k]);
const olasi = (p) => yuzde(Math.min(0.99, Math.max(0.01, p)));
const birimli = (v, birim, n) => (birim === "%" ? "%" + sayi(v, n) : `${sayi(v, n)} ${birim}`);
const hepsine = (sinif, f) => document.querySelectorAll("." + sinif).forEach(f);
let senListe = [], senListeHam = "", senHam = "", senaryo = null, senAd = "", senAn = 0, senOynuyor = null, senIstek = 0;
async function senaryoAl() {
  if ($("#senaryo").hidden && $("#canli").hidden) return;
  try {
    const l = await json("/senaryolar"), ozet = JSON.stringify(l.map((x) => [x.dosya, x.ad, !!x.hata]));
    senListe = l;
    if (ozet !== senListeHam) {
      senListeHam = ozet;
      if (!l.some((x) => x.dosya === senAd)) senAd = l[0]?.dosya ?? "";
      hepsine("sec-senaryo", (s) => { s.innerHTML = l.map((x) => `<option value="${kacis(x.dosya)}">${kacis(x.ad)}${x.hata ? " (hatalı dosya)" : ""}</option>`).join(""); s.value = senAd; });
    }
    $("#ortam").hidden = !l.length;
    await senSec();
  } catch { $("#sen-aciklama").textContent = "Senaryolar okunamadı. Program çalışıyor mu?"; }
}
async function senSec(yeni) {
  const no = ++senIstek, m = await fetch(`/senaryolar?dosya=${encodeURIComponent(senAd)}&kisi=${sabit.kamera ? $(".sen-kaynak").value : "senaryo"}`).then((r) => r.text());
  if (no !== senIstek || (m === senHam && !yeni)) return; // bu arada başka senaryo seçildi ya da bir şey değişmedi
  const degisti = senaryo?.dosya !== senAd;
  senHam = m; senaryo = senAd ? JSON.parse(m) : null;
  const A = senaryo?.anlar;
  $("#sen-govde").hidden = !A;
  $("#sen-aciklama").textContent = !senaryo ? "senaryolar klasöründe dosya yok." : senaryo.hata ? `${senaryo.dosya}: ${senaryo.hata}` : senaryo.aciklama;
  if (!A) { senDur(); hepsine("sen-yorum", (e) => { e.textContent = $("#sen-aciklama").textContent; }); $("#ortam-olcum").textContent = ""; return; }
  if (degisti) senAn = Math.max(0, A.findIndex((a) => a.yorum));
  senAn = Math.min(senAn, A.length - 1);
  hepsine("sen-kaydir", (k) => { k.max = A.length - 1; });
  const liste = (b, d) => (d.length ? `<h3>${b}</h3><ul>${d.map((u) => `<li>${kacis(u)}</li>`).join("")}</ul>` : "");
  $("#sen-uyari").innerHTML = liste("Dikkat", senaryo.uyari) + liste("Bu senaryoda çalışmayan modeller", senaryo.eksik);
  senCiz();
}
/* Ekrandaki an mobil uygulamaya da gider; kaydırırken her adım değil, duraksanan an gönderilir. */
const TELEFON = { gidiyor: "Telefonda da bu an görünüyor.", sensor: "Sınıfta gerçek sensör var: telefonda senaryo değil, sensörlerin sonucu görünüyor.", baglanti: "Telefona gönderilemiyor: internet ya da MQTT bağlantısı yok." };
let senBildirim = null, senGiden = "";
function senBildir(zorla) {
  if (!sabit.kamera || !senaryo?.anlar) return;
  const u = `/senaryo-an?dosya=${encodeURIComponent(senAd)}&kisi=${$(".sen-kaynak").value}&dk=${senaryo.anlar[senAn].dk}`, anahtar = u + JSON.stringify(senaryo.anlar[senAn]);
  if (!zorla && anahtar === senGiden) return;
  senGiden = anahtar;
  clearTimeout(senBildirim);
  senBildirim = setTimeout(async () => {
    try { $("#ortam-telefon").textContent = TELEFON[(await json(u)).telefon] ?? ""; } catch { senGiden = ""; }
  }, 200);
}
function senCiz() {
  if (!senaryo?.anlar) return;
  senBildir();
  const A = senaryo.anlar, su = A[senAn], var_ = (k) => A.some((a) => a[k] != null);
  const yorum = su.yorum || (su.dk - A[0].dk < 60 ? "Modeller karar için önce senaryonun ilk 1 saatini bekliyor." : "Bu an için yeterli ölçüm yok.");
  const ekler = Object.entries(su.ek).filter(([, v]) => v != null).map(([k, v]) => [buyut(k.replaceAll("_", " ")), typeof v === "number" ? v.toLocaleString("tr-TR", { maximumFractionDigits: 2 }) : v]);
  hepsine("sen-saat", (e) => { e.textContent = saatYaz(su.dk); });
  hepsine("sen-yorum", (e) => { if (e.textContent !== yorum) e.textContent = yorum; });
  hepsine("sen-kaydir", (k) => { k.value = senAn; });
  $("#ortam-olcum").textContent = [...senaryo.girdiler.filter((k) => !["kisi", "sicaklik_orta", "sicaklik_sag"].includes(k) && su[k] != null).map((k) => `${GIRDI[k][0]} ${birimli(su[k], GIRDI[k][1], GIRDI[k][2])}`), ...ekler.map(([k, v]) => `${k}: ${v}`)].join(" · ");
  const s = $("#sen-cizim"), G = s.clientWidth;
  if (!G) return;
  const serit = [
    ["klima", "Klima", (a) => ({ acik: "#1d6fb0", kapali: "#c3cdc4", kararsiz: "#9fbdd3" })[a.klima]],
    ["ariza", "Sensör", (a) => a.ariza && (a.ariza === "saglam" ? "#c3cdc4" : "#a3246b")],
  ].filter(([k]) => var_(k));
  const kisiVar = var_("kisi") || var_("kisi_tahmin"), sol = 92, ust = 6 + serit.length * 36, H = ust + (kisiVar ? 200 : 6) + 26;
  s.style.height = H + "px";
  s.setAttribute("viewBox", `0 0 ${G} ${H}`);
  const w = G - sol - 8, b = w / A.length, X = (j) => sol + b * j, taban = H - 26;
  let o = "";
  serit.forEach(([, ad, renk], n) => {
    o += `<text x="${sol - 10}" y="${6 + n * 36 + 18}" text-anchor="end">${ad}</text>`;
    A.forEach((a, j) => { o += `<rect x="${X(j)}" y="${6 + n * 36}" width="${b + 0.4}" height="26" fill="${renk(a) || "#eef1ea"}"/>`; });
  });
  if (kisiVar) {
    const enCok = Math.max(5, ...A.map((a) => Math.max(a.kisi ?? 0, a.kisi_tahmin ?? 0))), adim = [1, 2, 5, 10, 20, 50, 100].find((q) => enCok / q <= 4) ?? 200, tepe = adim * Math.ceil(enCok / adim);
    const Y = (v) => taban - (taban - ust - 26) * (v / tepe);
    for (let v = 0; v <= tepe; v += adim) o += `<line x1="${sol}" x2="${G - 8}" y1="${Y(v)}" y2="${Y(v)}" stroke="#d3dad0"/><text x="${sol - 10}" y="${Y(v) + 4}" text-anchor="end">${v}${v === tepe ? " kişi" : ""}</text>`;
    A.forEach((a, j) => { if (a.kisi) o += `<rect x="${X(j) + 1}" y="${Y(a.kisi)}" width="${Math.max(1, b - 2)}" height="${taban - Y(a.kisi)}" fill="#f07a2b"/>`; });
    let onceki = false;
    const yol = A.map((a, j) => { const v = a.kisi_tahmin; if (v == null) { onceki = false; return ""; } const p = `${onceki ? "L" : "M"}${(X(j) + b / 2).toFixed(1)} ${Y(v).toFixed(1)}`; onceki = true; return p; }).join("");
    if (yol) o += `<path d="${yol}" fill="none" stroke="#eef1ea" stroke-width="6"/><path d="${yol}" fill="none" stroke="#1d6fb0" stroke-width="3"/>`;
  }
  const renkler = [[var_("kisi"), "#f07a2b", senaryo.kamera ? "kameranın şu an saydığı" : "senaryodaki kişi sayısı"], [var_("kisi_tahmin"), "#1d6fb0", "sensörlerin tahmini (çizgi)"], [A.some((a) => a.klima === "acik"), "#1d6fb0", "klima açık"], [A.some((a) => a.klima === "kararsiz"), "#9fbdd3", "klima kararsız"], [A.some((a) => a.ariza && a.ariza !== "saglam"), "#a3246b", "sensör arızalı"], [serit.length, "#c3cdc4", [var_("klima") && "klima kapalı", var_("ariza") && "sensör sağlam"].filter(Boolean).join(", ")]];
  $("#sen-renk").innerHTML = renkler.filter(([v]) => v).map(([, r, y]) => `<span><i style="background:${r}"></i>${y}</span>`).join("");
  const seyrek = Math.max(1, Math.ceil(64 / b));
  A.forEach((a, j) => { if (j % seyrek === 0 && X(j) + 40 < G) o += `<text x="${X(j)}" y="${H - 6}">${saatYaz(a.dk)}</text>`; });
  s.innerHTML = o + `<line x1="${X(senAn) + b / 2}" x2="${X(senAn) + b / 2}" y1="0" y2="${taban}" stroke="#13201b" stroke-width="2"/>`;

  $("#sen-not").textContent = su.not;
  const satirlar = (d) => d.map(([a, v, alt]) => `<div><dt>${kacis(a)}</dt><dd>${kacis(v)}${alt ? `<small>${kacis(alt)}</small>` : ""}</dd></div>`).join("");
  const kaynak = senaryo.kamera ? "canlı kameradan" : "senaryodan";
  $("#sen-girdi").innerHTML = satirlar([...(su.kisi == null ? [] : [["Kişi sayısı", birimli(su.kisi, "kişi", 0), kaynak]]), ...senaryo.girdiler.filter((k) => k !== "kisi").map((k) => [GIRDI[k][0], su[k] == null ? "–" : birimli(su[k], GIRDI[k][1], GIRDI[k][2])])]);
  const r = [], neden = su.ariza && su.ariza !== "saglam" ? "Sıcaklık sensörü arızalı" : "";
  if (var_("kisi_tahmin")) r.push(["Sensörden kişi sayısı", su.kisi_tahmin == null ? "–" : `${sayi(su.kisi_tahmin, 0)} kişi`]);
  if (var_("ariza")) r.push(["Sıcaklık sensörü", ARIZA_SOZ[su.ariza] ?? "–"]);
  if (var_("klima")) r.push(["Klima", KLIMA_SOZ[su.klima] ?? "–", su.klima ? `açık olma olasılığı ${olasi(su.klima_p)}` : neden], ["Genel durum", su.genel ?? "–", su.genel ? "" : neden]);
  r.push(...ekler);
  $("#sen-sonuc").innerHTML = r.length ? satirlar(r) : "<p>Bu senaryodaki sütunlarla çalışan model yok.</p>";
}
function senDugme(acik) { hepsine("sen-oynat", (d) => { d.textContent = acik ? "Durdur" : "Oynat"; d.setAttribute("aria-pressed", acik); }); }
function senDur() { clearInterval(senOynuyor); senOynuyor = null; senDugme(false); }
hepsine("sec-senaryo", (s) => { s.onchange = () => { senDur(); senAd = s.value; hepsine("sec-senaryo", (d) => { d.value = senAd; }); senSec(true); }; });
hepsine("sen-kaydir", (k) => { k.oninput = () => { senDur(); senAn = +k.value; senCiz(); }; });
hepsine("sen-oynat", (d) => { d.onclick = () => {
  if (senOynuyor) return senDur();
  if (!senaryo?.anlar) return;
  if (senAn >= senaryo.anlar.length - 1) senAn = 0;
  senDugme(true);
  senOynuyor = setInterval(() => { senAn = Math.min(senAn + 1, senaryo.anlar.length - 1); senCiz(); if (senAn >= senaryo.anlar.length - 1) senDur(); }, 1500);
}; });
hepsine("sen-kaynak", (s) => { s.onchange = () => { hepsine("sen-kaynak", (d) => { d.value = s.value; }); senSec(true); }; });

/* Modeller */
const DERIN = { cnn: "CNN (sıfırdan)", vgg19: "VGG19", resnet50: "ResNet50", xception: "Xception", convnext: "ConvNeXt", efficientnet: "EfficientNetV2", convnext_base: "ConvNeXt-Base", swin: "Swin-B", clip_vit: "CLIP ViT-B/16", clip_vit_l: "CLIP ViT-L/14", siglip_l: "SigLIP 2 ViT-L/16", dfn_vit_l: "DFN CLIP ViT-L/14", clip_vit_kdef: "CLIP ViT-B/16 + KDEF", clip_vit_l_kdef: "CLIP ViT-L/14 + KDEF", clip_vit_kdef_expw: "CLIP ViT-B/16 + KDEF + ExpW", clip_vit_l_kdef_expw: "CLIP ViT-L/14 + KDEF + ExpW", clip_vit_kdef_kucuk: "CLIP ViT-B/16 + KDEF, küçültme", clip_vit_l_kdef_kucuk: "CLIP ViT-L/14 + KDEF, küçültme", yolov8m: "YOLOv8m", yolo11m: "YOLO11m", yolo26m: "YOLO26m", yolo26l: "YOLO26l", yolo26x: "YOLO26x", "rtdetr-l": "RT-DETR-L" };
const KLIMA_AD = { "Hep kapalı de (öğrenmesiz)": "Hiç öğrenmeyen", "Kişi sayısı > 12 ise açık (öğrenmesiz)": "Kural: 12'den çok kişi", "Extra Trees, gün bazlı, bizim sensör düzeni": "Extra Trees", "Extra Trees, hafta bazlı": "Extra Trees, hafta bazlı", "Extra Trees, rastgele bölme (şişirilmiş, karşılaştırma için)": "Rastgele bölme (yanıltıcı)" };
function modelCiz(s) {
  // Canlıdaki model grubu (keskin ve küçük yüzlerin doğrulamasıyla seçilen; yoksa keskin doğrulamadaki en iyi grup) tek modellerle aynı grafikte gösterilir.
  const grup = s.duygu_secilen?.[0] ?? [...s.duygu_birlesik].sort((x, y) => y["Doğrulama F1"] - x["Doğrulama F1"])[0];
  const grupAd = grup?.Model.includes(" + ") ? `${grup.Model.split(" + ").length} ağın ortalaması` : null;
  if (grupAd) s.duygu.push({ ...grup, Model: grupAd });
  const enIyi = (d, a, yon = 1) => d.filter((m) => typeof m[a] === "number").sort((x, y) => yon * (y[a] - x[a]))[0]?.Model;
  const klimaTablo = s.klima.map((m) => ({ ...m, Model: KLIMA_AD[m["Yöntem"]] })).filter((m) => m.Model);
  const arizaTablo = s.ariza.filter((m) => ["Özgün hassasiyetle eğitim", "Bizim sensörlere uyarlanmış"].includes(m.Model) && m["Yedek sensörün adımı"] === "1 °C").map((m) => ({ ...m, Model: m.Model.startsWith("Özgün") ? "Özgün model" : "Uyarlanmış" }));
  const koridor = arizaTablo.find((m) => m.Model === "Uyarlanmış")?.["Koridor sensörünü yakalama, ders saati"];
  const bolum = [
    { soru: "Yüz ifadesi ne?", d: s.duygu, a: "Doğruluk", sec: grupAd ?? enIyi(s.duygu, "Doğrulama F1"), yaz: (v) => "%" + sayi(100 * v), olcut: "test doğruluğu, 3.068 fotoğraf", metin: "Yedi ifade. Klasik modeller, sıfırdan CNN ve transfer öğrenme karşılaştırıldı. Seçilen: üç CLIP ağının ortalaması (iki ViT-L, bir ViT-B); RAF-DB'ye ek olarak poz verilmiş yüzlerle (KDEF) eğitildi. İkisi uzaktaki öğrenci için küçültülmüş fotoğraflarla, biri internetten toplanmış yüzlerle (ExpW) de eğitildi; seçim keskin ve 80, 64, 48 piksellik yüzlerin doğrulamasıyla yapıldı. Kameraya bakarak yapılan ifadelerde (KDEF'in görülmemiş 20 kişisi) doğruluk %72'den %92'ye çıktı; korkmuş %13'ten %75'e, kızgın %25'ten %91'e. Panelde korkmuş, şaşkınla birlikte gösterilir (ikisi yüzde en çok karışan çift); bu altı ifadede doğruluk RAF-DB'de %93,5, KDEF'te %95.", not: "Model yüz ifadesini okur, kişinin gerçekte ne hissettiğini bilemez. Veri: RAF-DB, KDEF, ExpW." },
    { soru: "Uyanık mı, uykulu mu?", d: s.yorgunluk, a: "Doğruluk", sec: s.yorgunluk_secilen[0]?.secilen, yaz: (v) => "%" + sayi(100 * v), olcut: "doğruluk, hiç görülmemiş 48 kişi", metin: "Göz kapanma süreleri, göz açıklığı ve esneme kişinin kendi normaliyle karşılaştırılır; karar son bir dakikaya dayanır.", not: "Canlıda uykulu yazısı 0,65 eşiğiyle verilir: yanlış alarm azalır, bazı uykulular kaçar. Veri: UTA-RLDD." },
    { soru: "Odaklanmış mı, dikkati dağınık mı?", d: s.dikkat, a: "Test ROC-AUC", sec: s.dikkat_secilen[0]?.secilen, yaz: (v) => sayi(v, 2), olcut: "ROC-AUC, hiç görülmemiş 21 kişi (0,50 rastgele)", metin: "Son 10 saniyedeki baş, bakış ve yüz kası hareketleri değerlendirilir. Telefon ve başını çevirme doğrudan görülür; telefonlu kişilerin %85 kadarında telefon bulunur (COCO, telefonsuzların %2'sinde yanılır).", not: "Tek kişi için kesin hüküm vermez; sınıfın oranına ve değişimine bakılmalıdır. Veri: DAiSEE." },
    { soru: "Kişileri hangi model buluyor?", d: s.yolo ?? [], a: "AP", sec: sabit.modeller?.kisi ?? enIyi(s.yolo ?? [], "AP"), yaz: (v) => sayi(v, 3), olcut: "AP, COCO'dan rastgele 500 fotoğraf, yalnızca kişi", metin: "YOLOv8, YOLO11, YOLO26 ve transformer tabanlı RT-DETR aynı fotoğraflarda karşılaştırıldı. Sınıftaki kişi sayısı ve yüz kadrajları buradan gelir.", not: "Fark en çok uzaktaki küçük kişilerde: arka sıralar için en büyük model seçildi. Veri: COCO val2017, modellerin eğitimde görmediği fotoğraflar." },
    { soru: "Sensörler kaç kişi diyor?", d: s.kisi_sayisi, a: "Test MAE", sec: enIyi(s.kisi_sayisi, "Doğrulama MAE", -1), yaz: (v) => sayi(v, 2), olcut: "ortalama hata (kişi), hiç görülmemiş 9 gün; düşük olan iyi", metin: "CO₂, sıcaklık, nem, ışık ve havalandırmadan regresyon. Etiket kameranın sayımıdır.", not: "Kalabalıkta düşük sayar: derslikte 30'dan fazla kişi varken ortalama 21 kişi eksik. Sınıfta sensör olmadığı için ortam senaryosuyla gösterilir. Veri: SDU üniversite binası." },
    { soru: "Klima açık mı?", d: klimaTablo, a: "F1", sec: "Extra Trees", yaz: (v) => sayi(v, 2), olcut: "F1, her gün kendisini görmemiş modelle (56 gün)", metin: "Sıcaklık ve nemin son bir saatteki değişimi, kişi sayısı, dış hava ve saatten sınıflandırma. Rastgele bölme sonucu şişirir; doğru sayı gün bazlı olandır.", not: "Hüseyin'in modeli. En çok kişi sayısına bakar; başka binada başarısı ölçülmedi. Klima kaydı şüpheli bulunan dönem dışarıda bırakıldı, orada modelin açık dediği anların çoğunda kayıt kapalı gösteriyor. Veri: CESI dersliği." },
    { soru: "Sıcaklık sensörü sağlam mı?", d: arizaTablo, a: "Yanlış alarm, ders saati", kucuk: true, sec: "Uyarlanmış", yaz: (v) => "%" + sayi(100 * v), olcut: "sağlam sensöre yanlış alarm, 1 °C adımlı yedeklerle; düşük olan iyi", metin: `One-Class SVM yalnızca sağlam ölçümleri öğrenir. Bizim sensörlerin kaba adımına göre yeniden eğitildi. Sınıftaki sensörün yerine koridordaki gerçek sensör konunca ölçümlerin ${koridor === undefined ? "bir kısmında" : yuzde(koridor) + " kadarında"} fark ediyor.`, not: "Hüseyin'in modeli. Koridorun sıcaklığı sınıfınkine yakınken fark edilemez; gerçek arıza kaydı olmadığı için başka ölçüm yok. Veri: CESI dersliği." },
  ];
  $("#modeller").innerHTML = `<h2>Hangi modeller karşılaştırıldı, hangisi seçildi?</h2><p>Bütün sonuçlar modelin eğitimde hiç görmediği kişilerden, günlerden veya fotoğraflardan gelir. Mavi çubuk seçilen modeli gösterir.</p>` +
    bolum.filter((b) => b.d.length).map((b) => {
      const ust = b.kucuk || b.a === "Test MAE" ? Math.max(...b.d.map((m) => m[b.a])) : 1, sec = b.d.find((m) => m.Model === b.sec) ?? b.d[0];
      return `<section class="model"><div><h3>${b.soru}</h3><b class="buyuk">${b.yaz(sec[b.a])}</b><span class="olcut">${DERIN[sec.Model] ?? sec.Model}, ${b.olcut}</span><p>${b.metin}</p><p class="dipnot">${b.not}</p></div>
      <div class="satirlar">${b.d.map((m) => `<div class="${m === sec ? "sec" : ""}"><span>${(DERIN[m.Model] ?? m.Model).replace("Hiç öğrenmeyen (en sık sınıf)", "Hiç öğrenmeyen").replace("Hiç öğrenmeyen (", "Öğrenmeyen (")}</span><i style="--p:${(100 * m[b.a]) / ust}%"></i><b>${b.yaz(m[b.a])}</b></div>`).join("")}</div></section>`;
    }).join("");
}

async function baslat() {
  sabit = await json("/sabit");
  $("#durumlar").innerHTML = sabit.durumlar.map((d, i) => satir(buyut(d), RENK[i])).join("");
  $("#ifadeler").innerHTML = sabit.ifadeler.map((d) => satir(buyut(d))).join("");
}
(async () => {
  await baslat();
  if (sabit.kamera) {
    $("#sen-kaynak-k").hidden = false;
    akis();
    gecmisAl(); setInterval(gecmisAl, 5000);
  } else { // senaryo/panel_ac.py: kamera yok
    $("#s-canli").hidden = true;
    hal("canli", "Ortam senaryosu, kamera kapalı");
    ac("senaryo");
  }
  senaryoAl(); setInterval(senaryoAl, 3000);
  setInterval(() => senBildir(true), 15000);
  new ResizeObserver(() => { if (!$("#canli").hidden) zamanCiz(); if (!$("#sensor").hidden) sensorCiz(); if (!$("#sinif").hidden) klimaCiz(); if (!$("#senaryo").hidden) senCiz(); }).observe(document.body);
  Promise.all([json("/sonuclar"), json("/sabit")]).then(([s, b]) => { sabit.modeller = b.modeller; modelCiz(s); }); // canlıda kullanılan YOLO işaretlensin
  sensor = await json("/sensor");
  $("#oda").innerHTML = [...new Set(sensor.map((s) => s.oda))].sort().map((o) => `<option value="${o}">${ODA[o] ?? o + ". oda"}</option>`).join("");
  gunler();
  klima = await json("/sinif-gunler");
  const gunleri = [...new Set(klima.map((s) => s.gun))], acik = gunleri.find((g) => klima.some((s) => s.gun === g && s.klima));
  $("#kgun").innerHTML = gunleri.map((g) => `<option value="${g}">${new Date(g).toLocaleDateString("tr-TR", { day: "numeric", month: "long", weekday: "long" })}${klima.some((s) => s.gun === g && s.klima) ? ", klima çalışmış" : ""}</option>`).join("");
  if (acik) $("#kgun").value = acik;
  klimaSec();
  setInterval(sinifAl, 5000);
  const h = location.hash.slice(2);
  if (["senaryo", "sensor", "sinif", "modeller"].includes(h)) ac(h);
})();
