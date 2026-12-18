"""Paths and Table 2 metadata for the separate 15-site Barkjohn smoke analysis."""
from nn_common import ROOT, sha256, save_json, portable_predict

DATA = ROOT/'02_Prepared_Datasets/Barkjohn_15_Sites'
SOURCE = DATA/'Barkjohn_15_sites_hourly.csv'
FOLDS = DATA/'Barkjohn_15_sites_fold_assignments.csv'
MODELS = ROOT/'03_Results/Trained_Models/15_Sites'
PAPER = 'https://doi.org/10.3390/s22249669'
DATA_DOI = 'https://doi.org/10.23719/1528138'
# The dates are study-period bounds, in the source's undocumented timezone.
SITES = [
    ('Bend_S','Bend, OR','M903 Nephelometry','Beachie Creek wildfire','2020-08-01','2020-10-19',1758,'nearby'),
    ('Boise_S','Boise, ID','BAM-1020','Aged OR smoke','2020-08-01','2020-10-20',1753,'nearby'),
    ('El Portal_S','El Portal, CA','E-BAM','Creek Fire','2020-08-20','2020-10-19',1279,'nearby'),
    ('Forks of S._S','Forks of Salmon, CA','E-BAM','Red Salmon Complex wildfire','2020-08-14','2020-10-20',1199,'nearby'),
    ('Hoopa_S','Hoopa, CA','E-BAM','Red Salmon Complex wildfire','2020-07-31','2020-10-20',1632,'nearby'),
    ('Keeler_S','Keeler, CA','TEOM','Creek wildfire','2020-08-01','2020-10-20',1876,'nearby'),
    ('Oakridge_S','Oakridge, OR','BAM-1022','Archie Creek wildfire','2020-08-01','2020-10-19',1865,'nearby'),
    ('Oroville_S','Oroville, CA','E-BAM','North Complex wildfire','2020-08-26','2020-10-15',1016,'nearby'),
    ('Tulelake_S','Tulelake, CA','E-BAM','Red Salmon Complex and Slater wildfires','2020-07-31','2020-10-20',1720,'nearby'),
    ('Atascadero','Atascadero, CA','BAM-1020','River-Dolan wildfire and ambient','2020-08-01','2020-10-19',1850,'see Table 2 text'),
    ('Happy Camp_S','Happy Camp, CA','E-BAM','Natchez wildfire','2018-08-11','2018-08-29',348,'collocated'),
    ('Missoula_S','Missoula, MT','BAM-1020','Prescribed','2019-07-18','2019-09-12',1152,'collocated'),
    ('Oakley_S','Oakley, UT','E-Sampler','Prescribed','2019-11-01','2019-11-04',48,'collocated'),
    ('Pinehurst_S','Pinehurst, CA','BAM-1020','Prescribed fire and aged wildfire smoke','2018-10-20','2018-10-27',157,'collocated'),
    ('RTP_S','RTP, NC','Grimm','Prescribed','2019-03-13','2019-03-31',429,'collocated'),
]
