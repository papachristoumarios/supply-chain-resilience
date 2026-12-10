import pandas as pd, numpy as np
# Extract a full multi-country WIOT 2014 sub-network and cache it (the .xlsb read is slow).
COUNTRIES = ['USA', 'CHN', 'DEU', 'JPN', 'GBR', 'FRA', 'ITA', 'KOR']
df = pd.read_excel('wiot.xlsb', sheet_name='2014', skiprows=2, nrows=2410)
V = df.values
rows = [i for i in range(V.shape[0]) if isinstance(V[i, 2], str) and V[i, 2] in COUNTRIES]
rows = np.array(rows)
country = np.array([V[i, 2] for i in rows])
# value matrix: node at row r occupies column r+1 (as in load_wiot). Vmat[a,b] = flow from node a to node b.
Vmat = V[np.ix_(rows, rows + 1)].astype(np.float64)
np.fill_diagonal(Vmat, 0.0)
print('nodes:', len(rows), '| countries:', dict(pd.Series(country).value_counts()))
print('Vmat nonneg?', (Vmat >= 0).all(), '| frac nonzero:', (Vmat > 0).mean().round(3), '| max:', Vmat.max())
np.savez_compressed('wiot_subset.npz', Vmat=Vmat, country=country, order=COUNTRIES)
print('saved wiot_subset.npz')
