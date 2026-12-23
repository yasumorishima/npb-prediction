# 12 球団の本拠地のデータの作り方

`site/parks/<名前>.json` を作るスクリプトです。サイトの表示には要りません。

```bash
pip install numpy scipy shapely
mkdir work && cd work                       # 空のフォルダで（地図の素材はリポジトリに入れない）
python ../parks_build/fetch.py              # OpenStreetMap から球場のまわりを取る（osm/）
python ../parks_build/build.py koshien      # ../site/parks/koshien.json を書く（名前を省くと 12 球場）
node ../tests/site_park_check.js            # 公表の距離・高さと照らし合わせる
```

| 項目 | もと | 確かさ |
|---|---|---|
| フェンスの距離と高さ | 公表の数字（2026 年）。両翼・左中間・中堅・右中間を、地図の外野の形かなめらかな線でつなぐ | 距離は公表値、間は推定 |
| 向き（どの建物が外野側か） | 地図のグラウンドの形に重ねた。甲子園・神宮・横浜・ZOZO・楽天は重なりのずれが中央値 1.5〜3.6 m。エスコンとマツダは門の位置と芝の端から | 測った値 |
| ドーム 4 球場とベルーナの向き・位置 | 屋根に隠れて重ねられない | おおよそ |
| まわりの建物・線路・海 | OpenStreetMap。高さの記録がない建物は、階数か種類からの推定 | 位置は測った値、高さは一部推定 |
| 客席・色・屋根・ビジョン（`looks.py`） | 手で書いたもの。写真・広告・球団のマークは使っていない | 似せて描いたもの。写真で確かめられたのは一部（マツダ、ベルーナ） |

描画の `site/park.js`・`parks.js`・`play.js` は mlb-win-probability と同じファイルです。直すときは全部のコピーを直します。

地図のデータ: © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)。`site/parks/*.json` の建物と海は OpenStreetMap から作ったもので、[ODbL](https://opendatacommons.org/licenses/odbl/) のもとで使えます。
