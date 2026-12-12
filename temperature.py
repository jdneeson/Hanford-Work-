from gwpy.timeseries import TimeSeries 
import numpy as np 
import matplotlib.pyplot as plt 

state = TimeSeries.get(
            'H1:PEM-CS_TEMP_ROOF_WEATHER_DEGC.min,m-trend',
            start=1422118818,
            end=1422129618,
            host='nds-1.dcs.ligo-wa.caltech.edu',
            port=31200,
            pad=np.nan,
    )
values = np.asarray(state.value, dtype=np.float64)

plt.plot(values)
plt.savefig('test_temp.png')