# The code inputs neighboring acoustic pings and implements the full frequency ML model to derive composition and rugosity
# Please ensure Python dependencies are installed and folder locations are correct before running

import os, sys
import numpy as np
from matplotlib import pyplot as plt
from echolab2.instruments import EK60
# https://github.com/noaa-afsc-mace/pyEcholab to install echolab2
from geopy.distance import geodesic
import math
from scipy import signal,  interpolate
from scipy.ndimage import uniform_filter
from numba import njit,  prange,  jit
import torch
from torch import nn
import torch.nn.functional as F
import csv
import traceback
import logging
from datetime import datetime

stamp=datetime.now().strftime("%m%d%Y_%H%M%S")
logging.basicConfig(filename='runlog_'+stamp+'.log',format='%(levelname)s:%(message)s', level=logging.INFO)
logging.info('Starting run')

os.environ['KMP_DUPLICATE_LIB_OK']='True'
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using {device} device")

# flags for the model type, do not change for the trained model provided
rugosity_mode=1
all_frequency_mode=1
depth_mode=1

# to be modified
acoutic_input_dir='E:\\' #location of .raw EK60 files
model_file_path='D:\\ML_class\\'

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
#        self.input = nn.Parameter(torch.ones(1,requires_grad = True))
        self.pool = nn.MaxPool2d(2, 2)        
        self.dropout = nn.Dropout(0.5)
        if all_frequency_mode==1:
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=7, stride=1, padding=0)
            self.conv2 = nn.Conv2d(6, 12, 5)
            self.conv3 = nn.Conv2d(12, 18, 3)
            self.fc1 = nn.Linear(3276, 256)
        else:
            self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1, padding=0)
            self.conv2 = nn.Conv2d(6, 12, 3)
            self.fc1 = nn.Linear(4428, 256)    
        if depth_mode==0:
            self.fc2 = nn.Linear(256,64)
        else: 
            self.fc2=nn.Linear(257, 64)
        if rugosity_mode==1:
            self.fc3 = nn.Linear(64, 6)
        else:
            self.fc3 = nn.Linear(64, 5)
        self.g1=nn.GroupNorm(2, 6)
        self.g2=nn.GroupNorm(4, 12)
        self.g3=nn.GroupNorm(6, 18)
#        self.linear_relu_stack = nn.Sequential(nn.Linear(28*28, 512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128, 10),)
    def forward(self, x, depth):
        x = self.pool(F.relu(self.g1(self.conv1(x))))
        x = self.pool(F.relu(self.g2(self.conv2(x))))
        if all_frequency_mode==1:
            x = self.pool(F.relu(self.g3(self.conv3(x))))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)        
        if depth_mode==1:
            x = torch.cat([x, depth], dim=1)
        x =F.relu(self.fc2(x))
        logits = F.relu(self.fc3(x))
#        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
model.load_state_dict(torch.load(model_file_path+'full_model.pt', map_location=torch.device('cpu')))
model.eval()

count=0
p60=os.listdir(acoutic_input_dir+'\\example_data')
possible_times=[]
for files in p60:
    if files[-3:]=='raw':
            possible_times.append(files[0:-4])
step=0.002
depth_grid=np.arange(0.033,3,step)
bottom_depth=[]
record_time=[]

# Pre-processing classes
@njit(parallel=True)
def get_mask( Sv_fft, filtered, a, b):
    mask=np.ones((a, b))
    for j in prange(0, b):
        for i in prange (0, a):
            if np.abs(Sv_fft[i, j])>3*filtered[i, j]:
                mask[i, j]=0
                if ((i-int(a*.5))/int(30))**2+((j-int(b*.5))/int(60))**2<1  :
                    mask[i, j]=1
    return mask
def denoised(Sv):
    a = np.shape(Sv)[0]
    b = np.shape(Sv)[1]
    Sv_fft = np.fft.fft2(Sv)
    Sv_fft = np.fft.fftshift(Sv_fft)
    filtered = uniform_filter(np.abs(Sv_fft), size=(25, 50))
    mask=get_mask( Sv_fft, filtered, a, b)
    mask[int(a*.5)-int(4*a/491): int(a*.5)+int(5*a/491), :]=1
#    plt.subplot(2, 1,1), plt.imshow(np.abs(Sv_fft), norm=LogNorm(vmin=10))
#    plt.subplot(2, 1,2), plt.imshow(mask)
#    plt.show()
#    plt.subplot(1,2,1),plt.imshow(Sv.T, vmin=-120, vmax=0)
    Sv=-np.abs(np.fft.ifft2(np.fft.ifftshift(np.multiply(Sv_fft, mask))))
#    plt.subplot(1,2,2),plt.imshow(Sv.T, vmin=-120, vmax=0)
#    plt.show()
    return Sv

n_pings=492 # Number of pings in a .raw file, the current value is specific to example data (NOAA 2017)
n_depths=5293 # Number of depth measurements in each ping,  the current value is specific to example data (NOAA 2017)


rawfile_counter=0 #this variable holds the starting value for the counter for rawfile indices
rawfiles_per_output_file = 500 % This splits the output csv file to control file size for large input datasets
for f in range(int(math.ceil(len(possible_times)/rawfiles_per_output_file))):# this is the number of output files we will end up with
    csv_file=model_file_path+'output_'+str(f+1)+'.csv'# filename
    writer_object.writerow(['Lat','Long','Depth(m)', 'Sand/Mud', 'Mixed Coarse','Cobble', 'Boulder', 'Bedrock', 'Rugosity(mm)'])
    f_object=open(csv_file, 'w')
    writer_object = csv.writer(f_object)# create file writing object
    writer_object.writerow(['Lat','Long','Depth(m)', 'Sand/Mud', 'Mixed Coarse','Cobble', 'Boulder', 'Bedrock', 'Rugosity(mm)'])

    for i in range(rawfiles_per_output_file):
        try:# this tryblock catches any issues and writes issues into the log file.  
            #extract ek60 filenames from list
            rawfiles = [acoutic_input_dir+'\\example_data\\'+possible_times[rawfile_counter]+'.raw']
            botfiles = [acoutic_input_dir+'\\example_data\\'+possible_times[rawfile_counter]+'.bot']
            # increment file counter
            rawfile_counter+=1
            #instantiate a new EK60 object
            ek60 = EK60.EK60()
            #read in files
            ek60.read_raw(rawfiles)
            ek60.read_bot(botfiles)
            # extract channels (frequencies)
            raw_data = ek60.get_channel_data(frequencies=[18000, 38000,  70000, 120000, 200000])
            raw_data_18 = raw_data[18000][0]
            # check that the file conforms to the shape we expect (most common shape) - if not move on to next file.
            if raw_data_18.shape[0]!=n_pings or raw_data_18.shape[1]!=n_depths:
                continue
            # pull out numpy arrays of raw data for all frequencies
            raw_data_38 = raw_data[38000][0]
            raw_data_70 = raw_data[70000][0]
            raw_data_120 = raw_data[120000][0]
            raw_data_200 = raw_data[200000][0]
            # extract cal data
            cal_18 = raw_data_18.get_calibration()
            cal_38 = raw_data_38.get_calibration()
            cal_70 = raw_data_70.get_calibration()
            cal_120 = raw_data_120.get_calibration()
            cal_200 = raw_data_200.get_calibration()
            # create empty arrays to hold the preprocessed acoustic input data, # pings padded by factor of 2
            Sv18=np.zeros((2*n_pings,n_depths ))
            Sv38=np.zeros((2*n_pings,n_depths ))
            Sv70=np.zeros((2*n_pings,n_depths ))
            Sv120=np.zeros((2*n_pings,n_depths ))
            Sv200=np.zeros((2*n_pings,n_depths ))
            # extract Sv data, denoise higher frequencies (70-200)
            Sv_38 = raw_data_38.get_Sv(calibration=cal_38, return_depth=True)# this one is special, we'll get other info from these
            Sv18[0:n_pings, :]=((raw_data_18.get_Sv(calibration=cal_18, return_depth=True)).data[0:n_pings,0:n_depths ])
            Sv38[0:n_pings, :]=((raw_data_38.get_Sv(calibration=cal_38, return_depth=True)).data[0:n_pings,0:n_depths ])
            Sv70[0:n_pings, :]=denoised((raw_data_70.get_Sv(calibration=cal_70, return_depth=True)).data[0:n_pings,0:n_depths ])
            Sv120[0:n_pings, :]=denoised((raw_data_120.get_Sv(calibration=cal_120, return_depth=True)).data[0:n_pings,0:n_depths ])
            Sv200[0:n_pings, :]=denoised((raw_data_200.get_Sv(calibration=cal_200, return_depth=True)).data[0:n_pings,0:n_depths ])
            # get geographic data
            Sv_38.set_navigation(ek60.nmea_data)
            # empty array for ping times (2X actual ping count)
            pingtimes=np.zeros(2*n_pings,  dtype='datetime64[ms]')
            # populate front with ping times, same for all frequencies
            pingtimes[0:n_pings]=Sv_38.ping_time[0:n_pings]
            # get bottom depth from the 38 khz 
            bottom_38_depth = raw_data_38.get_bottom(calibration=cal_38)
            # fill outlier bottom values with mean value
            bottom_38_depth.data[bottom_38_depth.data==0]=np.mean(bottom_38_depth.data) 
            # initialize data vectors associated with each ping 
            depth_data=np.zeros(len(pingtimes))
            lat_data=np.zeros(len(pingtimes))
            long_data=np.zeros(len(pingtimes))
            # fill nan or empty lats and longs with the mean
            Sv_38.latitude[np.isnan(Sv_38.latitude)] = np.mean(Sv_38.latitude[~np.isnan(Sv_38.latitude)])
            Sv_38.longitude[np.isnan(Sv_38.longitude)] = np.mean(Sv_38.longitude[~np.isnan(Sv_38.longitude)])
            lat_data [0:n_pings]=Sv_38.latitude[0:n_pings]
            long_data [0:n_pings]=Sv_38.longitude[0:n_pings]
            depth_data [0:n_pings]= bottom_38_depth.data[0:n_pings]
            # estimates speeds
            spd_data=np.zeros(len(pingtimes))
            #loop through pings
            for s_loop in range(1, len(Sv_38.ping_time)-1):
                #get position for previous ping
                origin = (Sv_38.latitude[s_loop-1], Sv_38.longitude[s_loop-1])
                # get position for next ping
                dest = (Sv_38.latitude[s_loop+1], Sv_38.longitude[s_loop+1])
                # if values are good, proceed
                if math.isnan(origin[0])==0 and math.isnan(dest[0])==0:
                    # how much time elapsed between ping behind and ping ahead
                    dur=(Sv_38.ping_time[s_loop+1]-Sv_38.ping_time[s_loop-1])/ np.timedelta64(1, 's')
                    # speed in m/s
                    spd_data[s_loop]=geodesic(origin, dest).meters/dur
            # remove spurious results, 10 m/s is too fast
            spd_data[spd_data>10]=0
            # loop though our speed estimates
            for s_loop in range(0, len(spd_data)):
                # check for outliers using z-score (difference between given speed and mean of 20 surrounding pings scaled by the std dev)
                Score = (spd_data[s_loop] -np.mean(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))]) )/ np.std(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))])
                if abs(Score)>2:# if z score is high, assign the mean value of surrounding pings
                    spd_data[s_loop]=np.mean(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))]) 
            # assign 0 values the global mean for the file
            spd_data[spd_data==0]=np.mean(spd_data)
            # apply filters to speed data to further smooth it 
            spd_data= signal.savgol_filter(spd_data, 51, 3)
            spd_data= signal.savgol_filter(spd_data, 31, 3)
            # median filter on depth - good way to remove occasional erroneous readings
            depth_data= signal.medfilt(depth_data, kernel_size=11)
            
        #Remove bad pings - This was initially written to deal with a particular contaminated raw data file, not implemented.
        #    to_delete=[]
        #    peak=np.max(Sv_38.data[:, 10:],  axis=1)
        #    for s_loop in range(0, len(Sv_38.latitude)):
        #        if peak[s_loop]<-25 or np.count_nonzero(np.isnan(Sv38[s_loop, :]))>0:
        #            to_delete=np.append(to_delete, int(s_loop))
        #    to_delete=np.asarray(to_delete,  dtype='int')
        #    pingtimes=np.delete(pingtimes,to_delete)
        #    spd_data=np.delete(spd_data, to_delete)
        #    Sv18=np.delete(Sv18, to_delete, 0)
        #    Sv38=np.delete(Sv38, to_delete, 0)
        #    Sv70=np.delete(Sv70, to_delete, 0)
        #    Sv120=np.delete(Sv120, to_delete, 0)
        #    Sv200=np.delete(Sv200, to_delete, 0)
        
            # now we iterate over the pings. To ensure we capture the 45m distance, pings 160:n+160 are processed for each raw file, i.e. adjacent raw files needed for pings at the ends. In case of a single raw file, depending on vessel        speeds, 160:n-160 may be processed. Note this would involve changing the data curation above from 2x to n_pings.
            for time_fixed in range(160,n_pings+160): 
                # empty array that holds our "acoustic image" that is the input into the classifier. The depth grid is set above and allows standardization of acoustic image across all collection depths
                acoustic_image=np.zeros((7*5, len(depth_grid)))
                # depth at ping 
                depth_est=depth_data[time_fixed]
                # normalize file sample depths to depth of this ping
                x=Sv_38.depth/depth_est
                # these next few lines map the normalized depths to the depth grid to establish the standardized acoustic image depth
                xnew=depth_grid[np.where(depth_grid>min(x))]
                xnew=xnew[np.where(xnew<max(x))]
                y=np.zeros((5*7, n_depths))
                # initialize distance vecor
                dist=np.zeros(len(spd_data))
                # Get distance from speed (in m)
                for s_loop in range(time_fixed+1, len(spd_data)-1):                    
                    dist[s_loop]=dist[s_loop-1]+spd_data[s_loop]*(pingtimes[s_loop+1]-pingtimes[s_loop])/ np.timedelta64(1, 's')
                for s_loop in range(time_fixed-1, 0, -1):                    
                    dist[s_loop]=dist[s_loop+1]-spd_data[s_loop]*(pingtimes[s_loop+1]-pingtimes[s_loop])/ np.timedelta64(1, 's')
                # backfill first value and ending values
                dist[0]=dist[1]-0.5
                dist[len(spd_data)-2]=dist[len(spd_data)-3]+0.5
                dist[len(spd_data)-1]=dist[len(spd_data)-2]+0.5
                # we only take pings that have sufficient distance from edges of file (25 or so meters) to avoid any edge effects 
                if min(dist)<-25 and max(dist)>25:
                    # find values in desired distance span 
                    shortind=np.where(np.logical_and(dist>-23,dist<23))[0].tolist()
                    # extend this list by one index on either side to satisfy interpolation rules
                    ind=[min(shortind)-1]+ shortind+[max(shortind)+1]
                    # interpolate to seven "ping" equal distance equivalents for each frequency, insert into acoustic image
                    f1 = interpolate.interp1d(dist[ind],Sv18[ind],axis=0)
                    y[0:31:5, :]=f1(np.arange(-22.5, 23, 7.5))
                    f2 = interpolate.interp1d(dist[ind],Sv38[ind],axis=0)
                    y[1:32:5, :]=f2(np.arange(-22.5, 23, 7.5))
                    f3 = interpolate.interp1d(dist[ind],Sv70[ind], axis=0)
                    y[2:33:5, :]=f3(np.arange(-22.5, 23, 7.5))
                    f4 = interpolate.interp1d(dist[ind],Sv120[ind],axis=0)
                    y[3:34:5, :]=f4(np.arange(-22.5, 23, 7.5))
                    f5 = interpolate.interp1d(dist[ind],Sv200[ind],axis=0)
                    y[4:35:5, :]=f5(np.arange(-22.5, 23, 7.5))
                    # more interpolation to fill in some holes in the data
                    fn = interpolate.interp1d(x,y,axis=1, kind='cubic')
                    id=np.where(xnew[0]==depth_grid)
                    acoustic_image[:, int(id[0]):int(id[0]+len(xnew))]=fn(xnew)

                    # now we inputput this acoustic "image" to the model
                    with torch.no_grad():
                        X=torch.zeros(1,1, 35,1484)
                        Xd=torch.zeros(1,1)
                        Xd[0, 0]=depth_est/240
                        X[0,0,  :, :]=torch.from_numpy(acoustic_image)
                        X = X.to(device, dtype = torch.float32)
                        Xd = Xd.to(device, dtype = torch.float32)
                        out=model(X, Xd)
                        sum=torch.sum(out[0,0:5])
                        out[0, 0:5]/=sum
                        out=torch.Tensor.cpu(out).detach().numpy()
                        if rugosity_mode==1:
                            writer_object.writerow([lat_data[time_fixed],long_data[time_fixed],depth_est, out[0, 0], out[0, 1], out[0, 2], out[0, 3], out[0, 4],  out[0, 5]*2126])
				#rugosity was normalized by 2126 while training
                        else:
                            writer_object.writerow([lat_data[time_fixed],long_data[time_fixed],depth_est, out[0, 0], out[0, 1],  out[0, 2], out[0, 3], out[0, 4]])
           
	    # log successful processing of this file                
            logging.info('Successful processing file '+possible_times[rawfile_counter]+' file counter = '+str(rawfile_counter))
            print('Successful processing file '+possible_times[rawfile_counter]+' file counter = '+str(rawfile_counter))
        except:
            t=traceback.format_exception(*sys.exc_info())
            txt=''
            for line in t:
                txt=txt+line+'\n'
            print(txt)
            logging.error('Issue with file ' + possible_times[rawfile_counter]+' file counter = '+str(rawfile_counter)+":"+txt)
   f_object.close()
