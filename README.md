![biomass.png](biomass.png)
# BIOMASS Gateway - QGIS plugin

This repository contains the code of a QGIS plugin for discovering, inspecting and processing ESA BIOMASS satellite data.
This project was initialized during the ESA Biomass MAAP hackathon 2026 hosted at ESOC.

---

## Overview
    
The **BIOMASS Gateway** plugin is intended to bridge the gap between ESA BIOMASS P-band radar products and
the GIS community. It aims to enable scientists and developers to visualize and analyze BIOMASS
products directly inside QGIS.

---
### Key Capabilities
The plugin is experimental and under active development. It currently offers:
* **MAAP catalogue search**: find BIOMASS products by collection, product type, cycle, frame, map extent and date, with footprints on the canvas and quicklook previews.
* **Streaming and download**: open MAAP rasters directly on the canvas, or download whole products in the background. Interrupted downloads can be resumed.
* **Local product browser**: inspect product folders (L1A–L2B) and load them with automatic false-colour or greyscale styling. L1 products are georeferenced on loading.
* **Processing Toolbox algorithms**:

| Algorithm | What it does |
|---|---|
| Warp product | Georeferences a raster or product folder, using the NetCDF geolocation grid, thin-plate spline or polynomials (orders 1–3) |
| Calibrate to Gamma0 (dB) | Calibrates L1A and L1B amplitude to gamma0 |
| Mosaic BIOMASS rasters | Builds a VRT mosaic from georeferenced rasters |
| RFI mitigation | Reduces radio frequency interference in L1A products |
| Polarimetric decomposition (Pauli / HSV) | Creates colour composites from L1A and L1C products |
| Validate BIOMASS product against reference raster | Reports bias, RMSE, R² and other statistics, with a difference raster and CSV |
| Gamma0 stability report | Checks how flat gamma0 is across range over uniform forest |

---
### Installation for users
Hopefully soon the plugin will be available in the QGIS Plugin official repository. For the time being, users can follow
the steps below to install it manually.
1. Download the latest `biomass_gateway.zip` from the [**Releases**](https://github.com/96francesco/qgis-biomass-gateway/releases) page.
2. In QGIS, navigate to the menu: **Plugins** > **Manage and Install Plugins...**
3. Select the **Install from ZIP** tab on the left sidebar.
4. Browse to the downloaded `.zip` file and click **Install Plugin**.
5. Ensure **Biomass Gateway** is checked in the **Installed** tab.
6. Launch the plugin panel using the **Biomass Gateway** toolbar icon or via **Plugins** > **Biomass Gateway**, or find the algorithms in the **Processing Toolbox** under **BIOMASS Gateway**.

---
### Usage

#### Requirements
* QGIS 3.34 or newer (3.x).
* SciPy, only for gamma0 calibration, RFI mitigation and polarimetric smoothing. The standard Windows installers already include it. If it is missing:
  * Windows (minimal OSGeo4W install): open the **OSGeo4W Shell** and run `python3 -m pip install scipy`
  * Debian/Ubuntu: `sudo apt install python3-scipy`
  * macOS: run `/Applications/<your QGIS app>.app/Contents/MacOS/python -m pip install scipy`, and repeat it after each QGIS update
* Matplotlib (optional), for the validation scatter plot.
* An ESA MAAP token, only for streaming and downloading.

#### 1. Set your MAAP token
1. Sign in to ESA MAAP and [generate a token](https://portal.maap.eo.esa.int/ini/services/auth/token/90dToken.php). It lasts 90 days.
2. In the plugin panel, open **Settings**, paste the token and click **Save token**.
3. Click **Test authentication** to check it.

The token is stored unencrypted in your QGIS settings. Use **Clear token** to remove it.

#### 2. Search and open products
1. Open the **MAAP search** tab and choose a collection. The product type and cycle filters need a single collection.
2. Optionally set a frame, a date range or **Use canvas extent**, then click **Search MAAP catalog**.
3. Select a result to see its details, footprint and quicklook.
4. Choose a raster and click **Load to canvas** to stream it, or click **Download** to save the whole product.

Streamed L1 products are placed only approximately. For accurate positioning, download the product and load it from the **Local Product Browser**, or use **Warp product**.

Downloads go to a `BIOMASS` folder in your home directory. You can change this in **Settings**.

#### 3. Open a local product
1. In the **Local Product Browser** tab, select the product folder (`BIO_S1_...`).
2. Check the product details and choose a resampling method.
3. Click **Load layer on canvas**.

#### 4. Process the data
The algorithms are in the **Processing Toolbox**, under **BIOMASS Gateway**.

**Calibrated gamma0 map**
1. Run **Calibrate to Gamma0 (dB)** on an L1A or L1B product folder. The result is still in radar geometry.
2. Run **Warp product** on the result, and select the original product folder too.
3. Optionally, combine several warped rasters with **Mosaic BIOMASS rasters**.

**Forest height validation**
1. Load an L2A forest height raster and, if available, its quality raster.
2. Load a reference canopy height raster.
3. Run **Validate BIOMASS product against reference raster**. By default, it excludes reference heights below 10 m and, if you add the quality raster, cells with a quality value of 20 or more.


---
### Contributing
To develop new features, integrate new algorithms or more please check [**`CONTRIBUTING.md`**](CONTRIBUTING.md) for 
local development setup, code architecture, etc.

**Disclaimer**: this is an open-source community tool developed for ESA BIOMASS MAAP hackathon and not an official ESA
product.
