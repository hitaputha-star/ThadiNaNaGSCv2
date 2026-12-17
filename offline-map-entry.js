// Bundles the offline vector-map libraries into www/offline-map-libs.js (global: OfflineLibs).
import * as PL from 'protomaps-leaflet';
import * as PM from 'pmtiles';
window.OfflineLibs = { leafletLayer: PL.leafletLayer, PMTiles: PM.PMTiles };
