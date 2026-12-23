# %% Trial 35093. Select the lower end of the visible coil on a magnified view, then match the actual pixels in each frame.
from cohort import *
t=35093
g=network[t]
raw=images(t)
# Pixel positions on the 162 by 144 inspection tiles in row-major frame order.
marks=np.array([
    [99,82],[102,79],[103,78],[105,76],[105,76],[105,76],[105,75],[105,76],
    [107,76],[107,76],[106,78],[106,78],[104,77],[103,78],[98,77],[95,76],
    [94,75],[93,75],[92,74],[93,74],[92,74],[92,74],[93,74],[92,74],
    [93,74],[92,74],[94,75],[93,76],[93,76],[93,76],[92,78],[92,78],
    [92,75],[91,74],[92,75],[93,74],[93,74],[95,74],[95,74],[96,74],
    [97,74],[96,74],[97,73],[97,74],[96,74],[96,73],[96,75],[96,75],
    [96,74],[96,74],[96,74],[96,74],[96,74],[96,74]])
ref=.5*(g[['left_x','left_y']].to_numpy()+g[['mean_x','mean_y']].to_numpy())-offset+(marks-[80.5,71.5])/1.5
pd.DataFrame(ref+offset,columns=['x','y']).to_csv(dest/'coil_marks.csv',index=False)
# %% Separate inner cap of 30675. A cable interferes with the outer fitting. 152 x 140 image tiles.
g=network[30675]
marks=np.array([[76,68],[71,68],[69,69],[68,70],[69,68],[68,67],
    [68,66],[70,66],[72,66],[74,68],[75,68],[76,68],
    [78,65],[81,64],[81,63],[79,62],[78,63],[78,63],
    [83,61],[88,60],[92,59],[94,57]])
p=g[['mean_x','mean_y']].to_numpy()+[18,-4]+(marks-[75.5,69.5])/2
pd.DataFrame(p,columns=['x','y']).to_csv(dest/'hub_marks.csv',index=False)
