"""The 12 home ballparks of NPB: published figures (metres) and how each one looks.
m: fence from the plate at the left pole, left-centre, centre, right-centre, right pole (None = not published: the mapped shape is used).
h: height of the outfield fence in metres. pitch: the field on the map, way/relation id, or the hole of a relation ("hole").
plate: [x, y, azimuth] in metres from the centre of the extract where the shape of the pitch cannot tell it (reason in README.md).
look: as in mlb-win-probability/parks_build/looks.py (angles from centre field, minus = left; feet)."""
P = {
 "koshien": dict(n="Hanshin Koshien Stadium", ja="阪神甲子園球場", team="阪神", m=[95, 118, 118, 118, 95], h=2.6, pitch=("way", 168946072)),
 "jingu": dict(n="Meiji Jingu Stadium", ja="明治神宮野球場", team="ヤクルト", m=[97.5, 112.3, 120, 112.3, 97.5], h=3.3, turf=1, pitch=("way", 126985292)),
 "yokohama": dict(n="Yokohama Stadium", ja="横浜スタジアム", team="DeNA", m=[94.2, 111.4, 117.7, 111.4, 94.2], h=5.0, turf=1, pitch=("hole", 2958080)),
 "tokyo": dict(n="Tokyo Dome", ja="東京ドーム", team="巨人", m=[100, 110, 122, 110, 100], h=4.24, turf=1, round=1),
 "nagoya": dict(n="Vantelin Dome Nagoya", ja="バンテリンドーム ナゴヤ", team="中日", m=[100, 110, 122, 110, 100], h=3.6, turf=1, round=1),
 "mazda": dict(n="Mazda Zoom-Zoom Stadium Hiroshima", ja="マツダスタジアム", team="広島", m=[101, 116, 122, 116, 100], h=2.5, plate=[-53, -19.4, 84.6]),
 "paypay": dict(n="Mizuho PayPay Dome Fukuoka", ja="みずほPayPayドーム福岡", team="ソフトバンク", m=[100, 110, 122, 110, 100], h=4.2, turf=1, round=1),
 "escon": dict(n="ES CON Field Hokkaido", ja="エスコンフィールドHOKKAIDO", team="日本ハム", m=[97, None, 122, None, 99], h=2.8, pitch=("way", 1161296046), plate=[20.5, 72.4, 135]),
 "zozo": dict(n="ZOZO Marine Stadium", ja="ZOZOマリンスタジアム", team="ロッテ", m=[99.5, 112.3, 122, 112.3, 99.5], h=3.3, turf=1, pitch=("way", 617646764)),
 "rakuten": dict(n="Rakuten Mobile Saikyo Park Miyagi", ja="楽天モバイル 最強パーク宮城", team="楽天", m=[100.1, 110, 122, 112, 100.1], h=2.0, pitch=("way", 263546779)),
 "belluna": dict(n="Belluna Dome", ja="ベルーナドーム", team="西武", m=[100, 116, 122, 116, 100], h=[4.37, 3.8, 3.2, 3.8, 4.37], turf=1, round=1, plate=[25, -48, 322], approx=1),
 "kyocera": dict(n="Kyocera Dome Osaka", ja="京セラドーム大阪", team="オリックス", m=[100, 116, 122, 116, 100], h=4.2, turf=1, round=1),
}

G = "#1f5a3c"; NAVY = "#1c3566"
LOOK = {
 # black earth over the whole infield, the silver roof, the ivy outside, big outfield stands, four towers and lamps on the roof
 "koshien": dict(seat=[G], wall="#1d5a3c", line="#ffd23f", skin=1, dirt="#5a463a", track="#5a463a", decks=[[-180, 180, [150, 0, 40], 0], [-180, -98, [150, 0, 40], 95], [98, 180, [150, 0, 40], 95], [-46, 46, [150], 0], [-9, 9, [40], 0]], canopy="#d9dee2",
   props=[["blackboard", 0, 110, 170, 50, 34], ["trees", -30, 230, 9], ["trees", 30, 230, 9]], facade="#4f7d45", trim="#2f5a38", eye=[-9, 9, 30, "#17422d"], lights=5, ground="#7c7a74"),
 # blue fence, ads on it, two towers of lamps, the woods of the shrine and the offices of Aoyama around it
 "jingu": dict(seat=["#2f6a9e"], seatmix=[[-46, 46, "#3a7a57"]], wall="#1d4f91", line="#ffd23f", pits=1, net=4.9, decks=[[-180, 180, [95, 0, 60], 0], [-180, -140, [95, 0, 60], 40], [140, 180, [95, 0, 60], 40], [-58, 58, [90], 0], [-8, 8, [30], 0]],
   props=[["screen", 0, 78, 130, 46, 34], ["bullpen", -62, -26, 40], ["bullpen", 62, -26, 40], ["trees", -46, 190, 12], ["trees", 46, 190, 12], ["trees", 0, 230, 10]], eye=[-8, 8, 28, "#17385f"], facade="#b9ab92", trim="#8d7f68", lights=6),
 # everything blue, the wings high above both sides (2019/2020), lamps on panels that widen upwards
 "yokohama": dict(seat=["#1f66b8"], wall="#1b56a4", line="#f0f0f0", pits=1, green=["#58a04a", "#3a8747"], decks=[[-180, 180, [120, 0, 0], 0], [-120, -62, [120, 0, 70], 0], [62, 120, [120, 0, 70], 0], [140, 180, [120, 0, 45], 25], [-180, -140, [120, 0, 45], 25], [-46, 46, [95], 0], [-8, 8, [28], 0]],
   props=[["screen", 0, 70, 150, 50, 44], ["trees", -30, 180, 9], ["trees", 30, 180, 9]], eye=[-8, 8, 32, "#143a6e"], facade="#e4e6e6", trim="#1f66b8", lights="y"),
 "tokyo": dict(seat=["#1f4e9c"], wall="#1c5a43", line="#f0f0f0", pits=1, decks=[[-180, 180, [125, 35, 80], 0], [-50, 50, [105], 0], [-7, 7, [0], 0]], eye=[-8, 8, 40, "#14251f"], roof=dict(k="air", h=184, c="#eceae4", wall="#c9cdd0"),
   props=[["band", -29, 29, 62, 25, 66], ["screen", 0, 46, 96, 36, 55]], facade="#dfe3e6"),
 # blue in front, light blue and pale green behind, cream upper deck; steel roof with a skylight; the wing seats of 2026 in front of the old fence
 "nagoya": dict(seat=["#2d6fb5"], seatdeck=["#8fc0dc", "#e2d9b8"], wall="#1b4f94", line="#ffd23f", pits=1, net=3.3, decks=[[-180, 180, [120, 35, 85], 0], [-50, 50, [95, 0, 60], 0], [-8, 8, [0], 0]], eye=[-8, 8, 44, "#10233f"], roof=dict(k="dome", h=219, c="#b9c1c8", wall="#9aa5ae", rings=1),
   props=[["band", -23, 23, 84, 32, 78], ["screen", 0, 66, 110, 34, 77]], facade="#c3c9cd"),
 # red seats, the open left side with the Shinkansen, the big stand and the scoreboard in right-centre
 "mazda": dict(seat=["#b3262e"], wall="#1f4d3a", line="#ffd23f", decks=[[-180, 180, [110, 30, 60], 0], [-180, -110, [110, 30, 60], 45], [110, 180, [110, 30, 60], 45], [-60, -10, [48], 0], [-10, 12, [0], 0], [12, 58, [55, 0, 0], 0], [20, 44, [55, 0, 55], 0]],
   props=[["screen", 4, 70, 160, 54, 40], ["express", -830, 400, -300, 2250, 42], ["trees", -28, 110, 9]], eye=[-9, 9, 26, "#1b4634"], facade="#cfcac2", trim="#8f2028", ridge="#5d7a68", ridgeh=[-70, 90, 105], lights=6),
 # green seats, the roof of titanium panels, the terrace of 2015 in front of the old high wall, the wide board
 "paypay": dict(seat=["#2f7d5a"], wall="#1c5c46", line="#ffd23f", pits=1, decks=[[-180, 180, [125, 40, 75], 0], [-48, 48, [100], 0], [-9, 9, [0], 0]], eye=[-9, 9, 40, "#10291f"], roof=dict(k="dome", h=275, c="#a9b4ba", wall="#b9a58c", rings=1),
   props=[["band", -33, 33, 74, 28, 64], ["screen", 0, 52, 180, 44, 58]], facade="#b9a58c"),
 # gable roof that slides, the glass wall behind centre field, two long boards, TOWER 11 with rooms behind left field
 "escon": dict(seat=["#24303a"], wall="#1d3a4a", line="#e9e4d2", decks=[[-180, 180, [120, 35, 80], 0], [-46, 46, [0], 0], [-44, -12, [50], 0], [12, 44, [45], 0]], eye=[-9, 9, 30, "#16262e"], roof=dict(k="gable", h=232, c="#3a3f44", wall="#5a4a42"),
   props=[["screen", 112, 118, 282, 52, 92], ["screen", -112, 118, 282, 52, 92], ["block", -31, 440, 120, 44, 70, "#7c5a46"], ["trees", 0, 170, 9]], facade="#5a4a42", trim="#23282d", ground="#6f8a5a"),
 # a round white bowl by the sea
 "zozo": dict(seat=["#5a7f9c"], wall="#1d5a45", line="#ffd23f", pits=1, decks=[[-180, 180, [115, 0, 75], 0], [-46, 46, [95, 0, 40], 0], [-7, 7, [20], 0]], props=[["screen", 0, 90, 170, 52, 52], ["trees", -40, 230, 9], ["trees", 40, 230, 9]], eye=[-7, 7, 36, "#174433"], facade="#eceeee", trim="#dfe3e4", lights=8, water=[0, 1500], ground="#8a917f"),
 # crimson seats, the big wheel and the park behind left field
 "rakuten": dict(seat=["#8c1f2f"], wall="#1b3f63", line="#ffd23f", decks=[[-180, 180, [105, 0, 55], 0], [-180, -120, [105, 0, 55], 40], [120, 180, [105, 0, 55], 40], [-46, 46, [70], 0], [-10, 10, [0], 0]],
   props=[["screen", 16, 80, 88, 53, 42], ["wheel", -30, 130, 118], ["trees", -16, 120, 7], ["trees", 30, 120, 9]], eye=[-8, 8, 28, "#18384f"], facade="#d9d4cb", trim="#7b1a2a", lights=6),
 # a white roof on pillars, no walls: the wooded hills are seen under it
 "belluna": dict(seat=["#2c5fa8"], wall="#1b4c8c", line="#ffd23f", pits=1, decks=[[-180, 180, [170, 0, 0], 0], [-46, 46, [80], 0], [-10, 10, [0], 0]], eye=[-9, 9, 34, "#15345e"], roof=dict(k="umbrella", h=200, c="#b4bcc2", oval=1),
   props=[["screen", 0, 80, 151, 43, 40], ["trees", -30, 230, 14], ["trees", 30, 230, 14]], facade="#cfd3d2", ground="#5f7f4f", ridge="#4a7448", ridgeh=[-180, 180, 190]),
 # light blue seats, the ring of the roof that moves up and down
 "kyocera": dict(seat=["#6fa9cf"], wall="#1a3f78", line="#ffd23f", pits=1, decks=[[-180, 180, [115, 35, 85], 0], [-48, 48, [95, 0, 60], 0], [-8, 8, [0], 0]], eye=[-8, 8, 42, "#101d33"], roof=dict(k="dome", h=236, c="#c5ccd3", wall="#aeb6bd", rings=1),
   props=[["screen", 0, 80, 200, 46, 62]], facade="#c9ced2"),
}
for k, v in LOOK.items(): P[k]["look"] = v
