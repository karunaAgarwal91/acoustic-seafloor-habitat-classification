# The code inputs neighboring acoustic pings and implements the full frequency ML model to derive composition and rugosity
# Please ensure Python dependencies are installed and folder locations are correct before running

import os, sys
import numpy as np
from matplotlib import pyplot as plt
from echolab2.instruments import EK60
from echolab2.instruments import EK80
# https://github.com/noaa-afsc-mace/pyEcholab to install echolab2
from geopy.distance import geodesic
import math
from scipy import signal,  interpolate
from scipy.ndimage import uniform_filter
from numba import njit,  prange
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

# to be modified - User input for paths and configuration
print("\n=== Acoustic Seafloor Habitat Classification ===")
print("Please provide the following configuration:\n")

# Get input directory
default_input = 'C:\\Users\\karun\\Downloads\\ek2024\\'
acoutic_input_dir = input(f"Enter path to .raw and .bot EK files directory [{default_input}]: ").strip()
if not acoutic_input_dir:
    acoutic_input_dir = default_input
if not acoutic_input_dir.endswith('\\'):
    acoutic_input_dir += '\\'

# Get model directory
default_model = 'C:\\Users\\karun\\OneDrive\\Documents\\Github\\acoustic-seafloor-habitat-classification\\model\\'
model_file_path = input(f"Enter path to model directory [{default_model}]: ").strip()
if not model_file_path:
    model_file_path = default_model
if not model_file_path.endswith('\\'):
    model_file_path += '\\'

# Get output directory
default_output = 'C:\\Users\\karun\\OneDrive\\Documents\\Github\\acoustic-seafloor-habitat-classification\\model\\'
data_output_path = input(f"Enter path to output directory [{default_output}]: ").strip()
if not data_output_path:
    data_output_path = default_output
if not data_output_path.endswith('\\'):
    data_output_path += '\\'

# Create output directory if it doesn't exist
os.makedirs(data_output_path, exist_ok=True)

# Get file naming format
default_format = "SJF-D%Y%m%d-T%H%M%S"
file_date_time_format = input(f"Enter file date/time format [{default_format}]: ").strip()
if not file_date_time_format:
    file_date_time_format = default_format

# Get date range
print("\nDate Range Options:")
print("  - Enter '0' for start to begin with FIRST file in folder")
print("  - Enter '1' for end to finish with LAST file in folder")
print("  - Or enter specific date/time (MM/DD/YYYY HH:MM:SS)")
print("  Examples: '0' and '1' = all files, '0' and date = first to date, date and '1' = date to last")

default_start = "0"
start_date_str = input(f"\nEnter start date/time or '0' for first file [{default_start}]: ").strip()
if not start_date_str:
    start_date_str = default_start

if start_date_str == "0":
    start_date_time = 0
    print("Start: First available file")
else:
    start_date_time = datetime.strptime(start_date_str, "%m/%d/%Y %H:%M:%S")
    print(f"Start: {start_date_time}")

default_end = "1"
end_date_str = input(f"Enter end date/time or '1' for last file [{default_end}]: ").strip()
if not end_date_str:
    end_date_str = default_end

if end_date_str == "1":
    end_date_time = 1
    print("End: Last available file")
else:
    end_date_time = datetime.strptime(end_date_str, "%m/%d/%Y %H:%M:%S")
    print(f"End: {end_date_time}")
    print(f"\nDate range filter: {start_date_time} to {end_date_time}")

#print(f"\nConfiguration:")
#print(f"  Input directory: {acoutic_input_dir}")
#print(f"  Model directory: {model_file_path}")
#print(f"  Output directory: {data_output_path}")
#print(f"  File format: {file_date_time_format}")
#print(f"  Date range: {start_date_time} to {end_date_time}")
#print()

# Get instrument type
print("\nInstrument Type:")
print("60 = EK60")
print("80 = EK80")
ek_input = input("Enter instrument type (60 or 80) [80]: ").strip()
if not ek_input:
    ek_60_80 = 80
else:
    ek_60_80 = int(ek_input)
    if ek_60_80 not in [60, 80]:
        print("Invalid input. Using default: 80")
        ek_60_80 = 80
        print(f"Using EK{ek_60_80}")

# Get frequency mode
print("\nFrequency Mode:")
print("1 = All 5 frequencies (18, 38, 70, 120, 200 kHz) with rugosity estimation")
print("0 = 2 frequencies (38, 120 kHz) without rugosity")
freq_input = input("Enter frequency mode (0 or 1) [1]: ").strip()
if not freq_input:
    all_frequency_mode = 1
else:
    all_frequency_mode = int(freq_input)
    if all_frequency_mode not in [0, 1]:
        print("Invalid input. Using default: 1")
        all_frequency_mode = 1

# Set rugosity mode based on frequency mode
if all_frequency_mode == 1:
    rugosity_mode = 1
else:
    rugosity_mode = 0

depth_mode = 1  # Always on
# n_pings=492 # Number of pings in a .raw file, the current value is specific to example data (NOAA 2017)
# n_depths=5293 # Number of depth measurements in each ping,  the current value is specific to example data (NOAA 2017)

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
model_name=os.listdir(model_file_path)
model_name=model_name[model_name[-3:]=='.pt']
model.load_state_dict(torch.load(model_file_path+'full_model.pt', map_location=torch.device('cpu')))
model.eval()

p60=os.listdir(acoutic_input_dir)
possible_times=[]
bot_times=[]
for files in p60:
    #if files[-3:]=='raw':
    #        possible_times.append(files[0:-4])
   # elif files[-3:]=='bot':
     #       bot_times.append(files[0:-4])
     if files.endswith('.raw') or files.endswith('.bot'):
        # Determine if file should be included based on date range
        include_file = False
        
        if start_date_time == 0 and end_date_time == 1:
            # Process all files (0 to 1)
            include_file = True
        elif start_date_time == 0:
            # From first file to specific end date
            file_date_time = datetime.strptime(files[0:-4], file_date_time_format)
            include_file = (file_date_time < end_date_time)
        elif end_date_time == 1:
            # From specific start date to last file
            file_date_time = datetime.strptime(files[0:-4], file_date_time_format)
            include_file = (file_date_time > start_date_time)
        else:
            # Specific date range
            file_date_time = datetime.strptime(files[0:-4], file_date_time_format)
            include_file = (file_date_time > start_date_time and file_date_time < end_date_time)
        
        if include_file:
            if files.endswith('.raw'):
                    possible_times.append(files[0:-4])
            elif files.endswith('.bot'):
                    bot_times.append(files[0:-4])
bot_times.sort()
step=0.002
depth_grid=np.arange(0.033,3,step)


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


rawfile_counter=0 #this variable holds the starting value for the counter for rawfile indices
#rawfiles_per_output_file = 500 # This splits the output csv file to control file size for large input datasets
rawfiles_per_output_file = len(possible_times)
for f in range(int(math.ceil(len(possible_times)/rawfiles_per_output_file))):# this is the number of output files we will end up with
    csv_file=model_file_path+'output_'+str(f+1)+'.csv'# filename
    f_object=open(csv_file, 'w')
    writer_object = csv.writer(f_object)# create file writing object
    writer_object.writerow(['Lat','Long','Depth(m)', 'Sand/Mud', 'Mixed Coarse','Cobble', 'Boulder', 'Bedrock', 'Rugosity(mm)'])

    for i in range(rawfiles_per_output_file):
        try:# this tryblock catches any issues and writes issues into the log file.  
            if ek_60_80==60:
            #instantiate a new EK60 object
                ek = EK60.EK60()
            else:
                ek=EK80.EK80()
            rawfiles = [acoutic_input_dir+possible_times[rawfile_counter]+'.raw', acoutic_input_dir+possible_times[rawfile_counter+1]+'.raw']
            ek.read_raw(rawfiles[0])
            tmp_data = ek.get_channel_data(frequencies=[38000])
            tmp_data_38 = tmp_data[38000][0]
            n_pings_1=tmp_data_38.shape[0]
            ek.read_raw(rawfiles)
            
            # Find the latest bot file at or before each raw file time
            matching_bot = []
            
            # Find bot file for first raw file (rawfile_counter)
            current_raw_time = possible_times[rawfile_counter]
            matching_bot_first = None
            for bot_time in bot_times:
                if bot_time <= current_raw_time:
                    matching_bot_first = bot_time
                else:
                    break
            if matching_bot_first:
                matching_bot.append(matching_bot_first)
            
            # Find bot file for second raw file (rawfile_counter+1)
            current_raw_time = possible_times[rawfile_counter+1]
            matching_bot_second = None
            for bot_time in bot_times:
                if bot_time <= current_raw_time:
                    matching_bot_second = bot_time
                else:
                    break
            if matching_bot_second not in matching_bot:
                matching_bot.append(matching_bot_second)
            
            # Read bot files if any were found (0, 1, or 2 files)
            if len(matching_bot) > 0:
                botfiles = [acoutic_input_dir+bot+'.bot' for bot in matching_bot]
                ek.read_bot(botfiles)
            # increment file counter
            rawfile_counter+=1            
           
            
            # extract channels (frequencies)
            if all_frequency_mode==1:
                raw_data = ek.get_channel_data(frequencies=[18000, 38000,  70000, 120000, 200000])
            else:
                raw_data = ek.get_channel_data(frequencies=[38000, 120000])
            raw_data_38 = raw_data[38000][0]                   
                
            # check that the file conforms to the shape we expect (most common shape) - if not move on to next file.
            # if raw_data_18.shape[0]!=n_pings or raw_data_18.shape[1]!=n_depths:
            #     continue
            # pull out numpy arrays of raw data for all frequencies            
            raw_data_120 = raw_data[120000][0] 
            if all_frequency_mode==1:
                raw_data_18 = raw_data[18000][0]
                raw_data_70 = raw_data[70000][0]
                raw_data_200 = raw_data[200000][0]
            # extract cal data
            cal_38 = raw_data_38.get_calibration()            
            cal_120 = raw_data_120.get_calibration()
            if all_frequency_mode==1:
                cal_18 = raw_data_18.get_calibration()
                cal_70 = raw_data_70.get_calibration()
                cal_200 = raw_data_200.get_calibration()

            Sv_38 = raw_data_38.get_Sv(calibration=cal_38, return_depth=True)# this one is special, we'll get other info from these
            # get geographic data
            Sv_38.set_navigation(ek.nmea_data)
            # get bottom depth from the 38 khz 
            bottom_38_depth = raw_data_38.get_bottom(calibration=cal_38)
            if bottom_38_depth is None:
                            continue
            # fill missing bottom values with local mean value (±10 neighbors)
            zero_indices = np.where((bottom_38_depth.data == 0) | np.isnan(bottom_38_depth.data))[0]
            for idx in zero_indices:
                start_idx = max(0, idx - 10)
                end_idx = min(len(bottom_38_depth.data), idx + 10)
                local_values = bottom_38_depth.data[start_idx:end_idx]
                local_values = local_values[(local_values != 0) & (~np.isnan(local_values))]  # Exclude zeros and NaNs
                if len(local_values) > 0:
                    bottom_38_depth.data[idx] = np.mean(local_values)
                else:
                    bottom_38_depth.data[idx] = np.nanmean(bottom_38_depth.data[(bottom_38_depth.data != 0)])
            #Limiting use case to 500m
            if np.min(bottom_38_depth.data) > 500:
                continue
            
            n_pings=raw_data_38.shape[0]
            n_depths=min(raw_data_38.shape[1],raw_data_120.shape[1])
            # create empty arrays to hold the preprocessed acoustic input data, # pings padded by factor of 2
#             Sv18=np.zeros((2*n_pings,n_depths ))
#             Sv38=np.zeros((2*n_pings,n_depths ))
#             Sv70=np.zeros((2*n_pings,n_depths ))
#             Sv120=np.zeros((2*n_pings,n_depths ))
#             Sv200=np.zeros((2*n_pings,n_depths ))

#             # extract Sv data, denoise higher frequencies (70-200)           
           
            Sv38=((raw_data_38.get_Sv(calibration=cal_38, return_depth=True)).data[0:n_pings,0:n_depths ])
            Sv120=denoised((raw_data_120.get_Sv(calibration=cal_120, return_depth=True)).data[0:n_pings,0:n_depths ])
            if all_frequency_mode==1:
                n_depths=min(n_depths,raw_data_18.shape[1])
                n_depths=min(n_depths,raw_data_70.shape[1])
                n_depths=min(n_depths,raw_data_200.shape[1])
                Sv38=((raw_data_38.get_Sv(calibration=cal_38, return_depth=True)).data[0:n_pings,0:n_depths ])
                Sv120=denoised((raw_data_120.get_Sv(calibration=cal_120, return_depth=True)).data[0:n_pings,0:n_depths ])
                Sv18=((raw_data_18.get_Sv(calibration=cal_18, return_depth=True)).data[0:n_pings,0:n_depths ])
                Sv70=denoised((raw_data_70.get_Sv(calibration=cal_70, return_depth=True)).data[0:n_pings,0:n_depths ])            
                Sv200=denoised((raw_data_200.get_Sv(calibration=cal_200, return_depth=True)).data[0:n_pings,0:n_depths ])
#             
#             # empty array for ping times (2X actual ping count)
#             pingtimes=np.zeros(2*n_pings,  dtype='datetime64[ms]')
#             # populate front with ping times, same for all frequencies
            pingtimes=Sv_38.ping_time[0:n_pings]
#            
           
            #if np.min(bottom_38_depth.data) <100:
            #     plt.imshow((raw_data_18.get_Sv(calibration=cal_18, return_depth=True)).data[:,0:12000])
            #     plt.show()
            #     plt.plot((raw_data_18.get_Sv(calibration=cal_18, return_depth=True)).data[np.argmin(bottom_38_depth.data),0:12000])
            #     plt.plot((raw_data_38.get_Sv(calibration=cal_38, return_depth=True)).data[np.argmin(bottom_38_depth.data),0:12000])
            #     plt.plot((raw_data_70.get_Sv(calibration=cal_70, return_depth=True)).data[np.argmin(bottom_38_depth.data),0:12000])
            #     plt.plot((raw_data_120.get_Sv(calibration=cal_120, return_depth=True)).data[np.argmin(bottom_38_depth.data),0:12000])
            #     plt.plot((raw_data_200.get_Sv(calibration=cal_200, return_depth=True)).data[np.argmin(bottom_38_depth.data),0:12000])
            #     plt.show()
#            
#             # initialize data vectors associated with each ping 
#             depth_data=np.zeros(len(pingtimes))
#             lat_data=np.zeros(len(pingtimes))
#             long_data=np.zeros(len(pingtimes))
#             # fill nan or empty lats and longs with local mean (±10 neighbors)
            nan_lat_indices = np.where(np.isnan(Sv_38.latitude))[0]
            for idx in nan_lat_indices:
                start_idx = max(0, idx - 10)
                end_idx = min(len(Sv_38.latitude), idx + 10)
                local_values = Sv_38.latitude[start_idx:end_idx]
                local_values = local_values[~np.isnan(local_values)] 
                if len(local_values) > 0:
                    Sv_38.latitude[idx] = np.mean(local_values)
                else:
                    Sv_38.latitude[idx] = np.mean(Sv_38.latitude[~np.isnan(Sv_38.latitude)])

            nan_long_indices = np.where(np.isnan(Sv_38.longitude))[0]
            for idx in nan_long_indices:
                start_idx = max(0, idx - 10)
                end_idx = min(len(Sv_38.longitude), idx + 10)
                local_values = Sv_38.longitude[start_idx:end_idx]
                local_values = local_values[~np.isnan(local_values)]  # Exclude NaNs from mean calculation
                if len(local_values) > 0:
                    Sv_38.longitude[idx] = np.mean(local_values)
                else:
                    Sv_38.longitude[idx] = np.mean(Sv_38.longitude[~np.isnan(Sv_38.longitude)])
            lat_data=Sv_38.latitude
            long_data =Sv_38.longitude
            depth_data = bottom_38_depth.data
#             # estimates speeds
            spd_data=np.zeros(len(pingtimes))
#             #loop through pings
            for s_loop in range(1, len(Sv_38.ping_time)-1):
#                 #get position for previous ping
                 origin = (Sv_38.latitude[s_loop-1], Sv_38.longitude[s_loop-1])
#                 # get position for next ping
                 dest = (Sv_38.latitude[s_loop+1], Sv_38.longitude[s_loop+1])
#                 # if values are good, proceed
                 if math.isnan(origin[0])==0 and math.isnan(dest[0])==0:
#                     # how much time elapsed between ping behind and ping ahead
                     dur=(Sv_38.ping_time[s_loop+1]-Sv_38.ping_time[s_loop-1])/ np.timedelta64(1, 's')
#                     # speed in m/s
                     spd_data[s_loop]=geodesic(origin, dest).meters/dur
#             # remove spurious results, 10 m/s is too fast
#             spd_data[spd_data>10]=0
#             # loop though our speed estimates
            for s_loop in range(0, len(spd_data)):
#                 # check for outliers using z-score (difference between given speed and mean of 20 surrounding pings scaled by the std dev)
                 Score = (spd_data[s_loop] -np.mean(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))]) )/ np.std(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))])
                 if abs(Score)>2:# if z score is high, assign the mean value of surrounding pings
                     spd_data[s_loop]=np.mean(spd_data[max(s_loop-10, 0):min(s_loop+10, len(spd_data))]) 
#             # assign 0 values the global mean for the file
            spd_data[spd_data==0]=np.mean(spd_data)
            # apply filters to speed data to further smooth it 
            spd_data= signal.savgol_filter(spd_data, 51, 3)
            spd_data= signal.savgol_filter(spd_data, 31, 3)
            # median filter on depth - good way to remove occasional erroneous readings
            depth_data= signal.medfilt(depth_data, kernel_size=11)
            # plt.plot(spd_data)
            # plt.show()
            # plt.plot(depth_data)
            # plt.show()
            
            
#         #Remove bad pings - This was initially written to deal with a particular contaminated raw data file, not implemented.
#         #    to_delete=[]
#         #    peak=np.max(Sv_38.data[:, 10:],  axis=1)
#         #    for s_loop in range(0, len(Sv_38.latitude)):
#         #        if peak[s_loop]<-25 or np.count_nonzero(np.isnan(Sv38[s_loop, :]))>0:
#         #            to_delete=np.append(to_delete, int(s_loop))
#         #    to_delete=np.asarray(to_delete,  dtype='int')
#         #    pingtimes=np.delete(pingtimes,to_delete)
#         #    spd_data=np.delete(spd_data, to_delete)
#         #    Sv18=np.delete(Sv18, to_delete, 0)
#         #    Sv38=np.delete(Sv38, to_delete, 0)
#         #    Sv70=np.delete(Sv70, to_delete, 0)
#         #    Sv120=np.delete(Sv120, to_delete, 0)
#         #    Sv200=np.delete(Sv200, to_delete, 0)
        
             # now we iterate over the pings. To ensure we capture the 45m distance, pings 160:n-160 are processed for each pair of raw file, i.e. adjacent raw files needed for pings at the ends. In case of a single raw file, depending on vessel        speeds, 160:n-160 may be processed. Note this would involve changing the data curation above.
            for time_fixed in range(160,n_pings_1+160): 
            # for time_fixed in range(np.argmin(depth_data),np.argmin(depth_data)+1): 
                # empty array that holds our "acoustic image" that is the input into the classifier. The depth grid is set above and allows standardization of acoustic image across all collection depths
                if all_frequency_mode==1:
                    acoustic_image=np.zeros((7*5, len(depth_grid)))
                else:
                    acoustic_image=np.zeros((7*2, len(depth_grid)))
                # depth at ping 
                depth_est=depth_data[time_fixed]
                # normalize file sample depths to depth of this ping
                x=Sv_38.depth[0:n_depths]/depth_est
                # these next few lines map the normalized depths to the depth grid to establish the standardized acoustic image depth
                xnew=depth_grid[np.where(depth_grid>min(x))]
                xnew=xnew[np.where(xnew<max(x))]
                if all_frequency_mode==1:
                    y=np.zeros((5*7, n_depths))
                else:
                    y=np.zeros((5*2, n_depths))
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
                    if all_frequency_mode==1:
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
                    else:
                        f1 = interpolate.interp1d(dist[ind],Sv38[ind],axis=0)
                        y[0:13:2, :]=f1(np.arange(-22.5, 23, 7.5))
                        f2 = interpolate.interp1d(dist[ind],Sv120[ind],axis=0)
                        y[1:14:2, :]=f2(np.arange(-22.5, 23, 7.5))
                    # more interpolation to fill in some holes in the data
                    fn = interpolate.interp1d(x,y,axis=1, kind='cubic')
                    id=np.where(xnew[0]==depth_grid)
                    acoustic_image[:, int(id[0]):int(id[0]+len(xnew))]=fn(xnew)
                    # plt.imshow(acoustic_image)
                    # plt.show()

                    # now we inputput this acoustic "image" to the model
                    with torch.no_grad():
                        X=torch.zeros(1,1, 35,1484)
                        Xd=torch.zeros(1,1)
                        Xd=torch.from_numpy(np.array([[depth_est/240]]))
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
