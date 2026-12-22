// 1. Load Alangdarreh Hyrcanian Forest boundary from GEE Assets
var ASSET_ID = 'projects/spatial-project-2026/assets/ALANGDAREH';
var alangdarreh = ee.FeatureCollection(ASSET_ID);
var roi = alangdarreh.geometry();

Map.centerObject(roi, 14);
Map.addLayer(alangdarreh, {color: 'red'}, 'Alangdarreh Boundary');

// 2. Cloud and shadow masking using Sentinel-2 SCL band
function maskS2clouds(image) {
  var scl = image.select('SCL');
  var mask = scl.neq(3)   // Cloud shadows
    .and(scl.neq(8))    // Cloud medium probability
    .and(scl.neq(9))    // Cloud high probability
    .and(scl.neq(10))   // Thin cirrus
    .and(scl.neq(11));  // Snow/ice

  var opticalBands = image.select('B.*').divide(10000);
  return image.addBands(opticalBands, null, true).updateMask(mask);
}

// 3. Compute forest spectral indices (NDVI, EVI, NDRE, NDMI)
function addForestIndices(img) {
  var ndvi = img.normalizedDifference(['B8', 'B4']).rename('NDVI');
  var ndre = img.normalizedDifference(['B8', 'B5']).rename('NDRE');
  var ndmi = img.normalizedDifference(['B8', 'B11']).rename('NDMI');
  var evi = img.expression(
    '2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))', {
      'NIR': img.select('B8'),
      'RED': img.select('B4'),
      'BLUE': img.select('B2')
    }).rename('EVI');

  return img.addBands([ndvi, evi, ndre, ndmi]);
}

// 4. Build peak growing-season median composites (June-September)
function getComposite(startYear, endYear) {
  var col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(roi)
    .filter(ee.Filter.calendarRange(startYear, endYear, 'year'))
    .filter(ee.Filter.calendarRange(6, 9, 'month'))
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
    .map(maskS2clouds)
    .map(addForestIndices);

  return col.select(['NDVI', 'EVI', 'NDRE', 'NDMI']).median().clip(roi);
}

var compEarly = getComposite(2017, 2019).rename(['NDVI_18', 'EVI_18', 'NDRE_18', 'NDMI_18']);
var compLate  = getComposite(2024, 2026).rename(['NDVI_25', 'EVI_25', 'NDRE_25', 'NDMI_25']);

// 5. Temporal deltas between periods
var deltaNDVI = compLate.select('NDVI_25').subtract(compEarly.select('NDVI_18')).rename('dNDVI');
var deltaEVI  = compLate.select('EVI_25').subtract(compEarly.select('EVI_18')).rename('dEVI');
var deltaNDRE = compLate.select('NDRE_25').subtract(compEarly.select('NDRE_18')).rename('dNDRE');
var deltaNDMI = compLate.select('NDMI_25').subtract(compEarly.select('NDMI_18')).rename('dNDMI');

// 6. Topographic covariates from SRTM
var dem   = ee.Image('USGS/SRTMGL1_003').clip(roi).rename('Elevation');
var slope = ee.Terrain.slope(dem).rename('Slope');

// 7. Assemble feature stack for ML modeling
var featureStack = compEarly
  .addBands(compLate)
  .addBands([deltaNDVI, deltaEVI, deltaNDRE, deltaNDMI, dem, slope])
  .toFloat();

Map.addLayer(deltaNDVI, {min: -0.2, max: 0.2, palette: ['red', 'white', 'green']}, 'dNDVI (Alangdarreh)');

// 8. Export GeoTIFF to Google Drive (EPSG:32640, 10 m)
Export.image.toDrive({
  image: featureStack,
  description: 'Alangdarreh_Forest_Change_Stack',
  folder: 'GEE_Exports',
  fileNamePrefix: 'Alangdarreh_Forest_Stack',
  region: roi,
  scale: 10,
  crs: 'EPSG:32640',
  maxPixels: 1e10
});
