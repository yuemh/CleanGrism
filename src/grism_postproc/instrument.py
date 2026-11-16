"""Constants of the 2D grism products and images this pipeline reads (NIRCam WFSS F356W GRISMR, one 2D spectrum per
object: 31 rows across the dispersion, 901 columns of 10 A from 3.1005 um, the object's trace on row 15).

To use 2D products of another size, wavelength grid or pixel scale, change these values; every stage reads them from
here. The image cutouts' own WCS gives their orientation and pixel scale wherever an image is resampled; CUTOUT_PIX is
used only to convert catalogue offsets in cutout pixels into grism pixels for neighbour positions.
"""
NROW, NCOL = 31, 901                 # rows (cross-dispersion) and columns (dispersion) of a 2D spectrum
TRACE_ROW = 15                       # row of the object's own trace
TRACE_ROWS = slice(13, 18)           # the five trace rows of the 1D extraction
WAVE0, DWAVE = 3.1005, 0.001         # um: wavelength of column 0 and step per column
WAVE0_A, DWAVE_A = round(WAVE0 * 1e4, 6), round(DWAVE * 1e4, 6)   # A: the same grid, exact decimals
GRISM_PIX, CUTOUT_PIX = 0.0629, 0.03  # arcsec per grism pixel and per image-cutout pixel
CUT_PER_GRISM = GRISM_PIX / CUTOUT_PIX   # cutout pixels per grism pixel
K_DISP = 0.981                       # grism columns per grism pixel of sky offset along the dispersion
IMAGE_HDU = "F356W"                  # extension of the image cutouts holding the detection band
EXT = {"spec": "SPEC2D", "line": "LINE2D", "weight": "WHT2D", "stats": "STATS"}   # extensions of a 2D spectrum
C_KMS = 299792.458                   # km/s: speed of light
O3, O3B, HB = 5008.240, 4960.295, 4862.683   # A: [O III] 5008, [O III] 4960 and H-beta (vacuum)
