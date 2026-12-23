/* The home ballpark of each club of NPB (parks/<name>.json, made by parks_build/). */
"use strict";
var HOMES = { 阪神: "koshien", ヤクルト: "jingu", DeNA: "yokohama", 巨人: "tokyo", 中日: "nagoya", 広島: "mazda", ソフトバンク: "paypay", 日本ハム: "escon", ロッテ: "zozo", 楽天: "rakuten", 西武: "belluna", オリックス: "kyocera" };
/* The ballparks of the given clubs, null where one cannot be read. */
var homesOf = clubs => Promise.all(clubs.map(c => (HOMES[c] ? Parks.get(HOMES[c], 9999, false) : null)));
if (typeof module !== "undefined") module.exports = { HOMES };
