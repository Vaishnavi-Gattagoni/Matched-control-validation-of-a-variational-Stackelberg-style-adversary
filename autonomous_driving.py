# Sanitized module extracted from autonomous_driving.ipynb/.py
# Keeps only imports, functions, and classes to avoid import-time side effects.

import torch

import torch

import torch.nn as nn

import numpy as np

from torch.autograd import Variable

import os

import glob

from collections import defaultdict

class Graph():
	""" The Graph Representation
	How to use:
		1. graph = Graph(max_hop=1)
		2. A = graph.get_adjacency()
		3. A = code to modify A
		4. normalized_A = graph.normalize_adjacency(A)
	"""
	def __init__(self,
				 num_node = 120,
				 max_hop = 1
				 ):
		self.max_hop = max_hop
		self.num_node = num_node 

	def get_adjacency(self, A):
		# compute hop steps
		self.hop_dis = np.zeros((self.num_node, self.num_node)) + np.inf
		transfer_mat = [np.linalg.matrix_power(A, d) for d in range(self.max_hop + 1)]
		arrive_mat = (np.stack(transfer_mat) > 0)
		for d in range(self.max_hop, -1, -1):
			self.hop_dis[arrive_mat[d]] = d

		# compute adjacency
		valid_hop = range(0, self.max_hop + 1)
		adjacency = np.zeros((self.num_node, self.num_node))
		for hop in valid_hop:
			adjacency[self.hop_dis == hop] = 1
		return adjacency

	def normalize_adjacency(self, A):
		Dl = np.sum(A, 0)
		num_node = A.shape[0]
		Dn = np.zeros((num_node, num_node))
		for i in range(num_node):
			if Dl[i] > 0:
				Dn[i, i] = Dl[i]**(-1)
		AD = np.dot(A, Dn)

		valid_hop = range(0, self.max_hop + 1)
		A = np.zeros((len(valid_hop), self.num_node, self.num_node))
		for i, hop in enumerate(valid_hop):
			A[i][self.hop_dis == hop] = AD[self.hop_dis == hop]
		return A

class Graph_Conv_Block(nn.Module):
	def __init__(self,
				 in_channels,
				 out_channels,
				 kernel_size,
				 stride=1,
				 dropout=0,
				 residual=True):
		super().__init__()

		assert len(kernel_size) == 2
		assert kernel_size[0] % 2 == 1
		padding = ((kernel_size[0] - 1) // 2, 0)
		
		self.gcn = ConvTemporalGraphical(in_channels, out_channels, kernel_size[1])
		self.tcn = nn.Sequential(
			nn.BatchNorm2d(out_channels),
			nn.ReLU(inplace=False),
			nn.Conv2d(
				out_channels,
				out_channels,
				(kernel_size[0], 1),
				(stride, 1),
				padding,
			),
			nn.BatchNorm2d(out_channels),
			nn.Dropout(dropout, inplace=False),
		)

		if not residual:
			self.residual = lambda x: 0
		elif (in_channels == out_channels) and (stride == 1):
			self.residual = lambda x: x
		else:
			self.residual = nn.Sequential(
				nn.Conv2d(
					in_channels,
					out_channels,
					kernel_size=1,
					stride=(stride, 1)),
				nn.BatchNorm2d(out_channels),
			)
		self.relu = nn.ReLU(inplace=False)

	def forward(self, x, A):
		res = self.residual(x)
		x, A = self.gcn(x, A)
		x = self.tcn(x) + res
		return self.relu(x), A

class ConvTemporalGraphical(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 t_kernel_size=1,
                 t_stride=1,
                 t_padding=0,
                 t_dilation=1,
                 bias=True):
        super().__init__()

        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(
            in_channels,
            out_channels * kernel_size,
            kernel_size=(t_kernel_size, 1),
            padding=(t_padding, 0),
            stride=(t_stride, 1),
            dilation=(t_dilation, 1),
            bias=bias)

    def forward(self, x, A):
        assert A.size(1) == self.kernel_size
        x = self.conv(x)
        n, kc, t, v = x.size()

        x = x.view(n, self.kernel_size, kc//self.kernel_size, t, v)
        x = torch.einsum('nkctv,nkvw->nctw', (x, A))

        return x.contiguous(), A

class EncoderRNN(nn.Module):
	def __init__(self, input_size, hidden_size, num_layers, isCuda=True):
		super(EncoderRNN, self).__init__()
		self.input_size = input_size
		self.hidden_size = hidden_size
		self.num_layers = num_layers
		self.isCuda = isCuda
		# self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
		self.lstm = nn.GRU(input_size, hidden_size*30, num_layers, batch_first=True)
		
	def forward(self, input):
		output, hidden = self.lstm(input)
		return output, hidden

class DecoderRNN(nn.Module):
	def __init__(self, hidden_size, output_size, num_layers, dropout=0.5, isCuda=True):
		super(DecoderRNN, self).__init__()
		self.hidden_size = hidden_size
		self.output_size = output_size
		self.num_layers = num_layers
		self.isCuda = isCuda
		# self.lstm = nn.LSTM(hidden_size, output_size, num_layers, batch_first=True)
		self.lstm = nn.GRU(hidden_size, output_size*30, num_layers, batch_first=True)

		#self.relu = nn.ReLU()
		self.sigmoid = nn.Sigmoid()
		self.dropout = nn.Dropout(p=dropout)
		self.linear = nn.Linear(output_size*30, output_size)
		self.tanh = nn.Tanh()
	
	def forward(self, encoded_input, hidden):
		decoded_output, hidden = self.lstm(encoded_input, hidden)
		# decoded_output = self.tanh(decoded_output)
		# decoded_output = self.sigmoid(decoded_output)
		decoded_output = self.dropout(decoded_output)
		# decoded_output = self.tanh(self.linear(decoded_output))
		decoded_output = self.linear(decoded_output)
		# decoded_output = self.sigmoid(self.linear(decoded_output))
		return decoded_output, hidden

class Seq2Seq(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout=0.5, isCuda=True):
        super(Seq2Seq, self).__init__()
        self.isCuda = isCuda
        self.encoder = EncoderRNN(input_size, hidden_size, num_layers, isCuda)
        self.decoder = DecoderRNN(hidden_size, hidden_size, num_layers, dropout, isCuda)

        # Additional layers for mean and variance estimation
        self.mean_layer = nn.Linear(hidden_size, hidden_size)  # Adjust output size as necessary
        self.var_layer = nn.Linear(hidden_size, hidden_size)   # Adjust output size as necessary

    def forward(self, in_data, last_location, pred_length, teacher_forcing_ratio=0, teacher_location=None):
        batch_size = in_data.shape[0]
        out_dim = self.decoder.output_size
        self.pred_length = pred_length

        outputs = torch.zeros(batch_size, self.pred_length, out_dim)
        means = torch.zeros(batch_size, self.pred_length, out_dim)
        variances = torch.zeros(batch_size, self.pred_length, out_dim)
        
        if self.isCuda:
            outputs = outputs.cuda()
            means = means.cuda()
            variances = variances.cuda()

        encoded_output, hidden = self.encoder(in_data)
        decoder_input = last_location

        for t in range(self.pred_length):
            # Decode and predict
            now_out, hidden = self.decoder(decoder_input, hidden)
            now_out += decoder_input
            outputs[:, t:t + 1] = now_out

            # Generate mean and variance for uncertainty (placeholder logic)
            mean = self.mean_layer(now_out)
            variance = F.softplus(self.var_layer(now_out))  # Use softplus to ensure non-negative variance
            means[:, t:t + 1] = mean
            variances[:, t:t + 1] = variance

            # Determine next decoder input
            teacher_force = np.random.random() < teacher_forcing_ratio
            decoder_input = (teacher_location[:, t:t + 1] if (teacher_location is not None) and teacher_force else now_out)

        return outputs, means, variances

def load_data(file_path):
    """Load data from a .txt file and return it as a numpy array."""
    with open(file_path, 'r') as file:
        data = [line.strip().split() for line in file]
    return np.array(data)

def extract_object_ids(data):
    """Extract unique object IDs for every 6 consecutive frames."""
    # Group data by frame ID
    frame_data = defaultdict(list)
    for line in data:
        frame_id = int(line[0])
        object_id = int(line[1])
        frame_data[frame_id].append(object_id)
    #print(frame_data)
    # Process each sequence of exactly 6 consecutive frames
    sorted_frames = sorted(frame_data.keys())
    object_sets = []

    for start_idx in range(0, len(sorted_frames) - history_frames + 1,6):
        frame_ids = sorted_frames[start_idx:start_idx + history_frames]

        # Collect unique object IDs for the 6 frames
        object_ids = set()
        for frame_id in frame_ids:
            object_ids.update(frame_data[frame_id])
        print(object_ids)

        # Save the object IDs if they are from exactly 6 frames
        if len(frame_ids) == history_frames:
            print(frame_ids)
            object_sets.append(object_ids)

    return object_sets

def save_object_ids(object_sets, output_file):
    """Save object IDs to the output file."""
    with open(output_file, 'w') as file:
        for obj_set in object_sets:
            file.write(' '.join(map(str, sorted(obj_set))) + '\n')

    print(f"Object IDs saved in {output_file}")

import numpy as np

import glob

import os

from scipy import spatial

import pickle

def get_frame_instance_dict(pra_file_path):
	'''
	Read raw data from files and return a dictionary: 
		{frame_id: 
			{object_id: 
				# 10 features
				[frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading]
			}
		}
	'''
	with open(pra_file_path, 'r') as reader:
		# print(train_file_path)
		content = np.array([x.strip().split(' ') for x in reader.readlines()]).astype(float)
		now_dict = {}
		for row in content:
			# instance = {row[1]:row[2:]}
			n_dict = now_dict.get(row[0], {})
			n_dict[row[1]] = row#[2:]
			# n_dict.append(instance)
			# now_dict[]
			now_dict[row[0]] = n_dict
	return now_dict

def process_data(pra_now_dict, pra_start_ind, pra_end_ind, pra_observed_last):
	visible_object_id_list = list(pra_now_dict[pra_observed_last].keys()) # object_id appears at the last observed frame 
	num_visible_object = len(visible_object_id_list) # number of current observed objects

	# compute the mean values of x and y for zero-centralization. 
	visible_object_value = np.array(list(pra_now_dict[pra_observed_last].values()))
	xy = visible_object_value[:, 3:5].astype(float)
	mean_xy = np.zeros_like(visible_object_value[0], dtype=float)
	m_xy = np.mean(xy, axis=0)
	mean_xy[3:5] = m_xy

	# compute distance between any pair of two objects
	dist_xy = spatial.distance.cdist(xy, xy)
	# if their distance is less than $neighbor_distance, we regard them are neighbors.
	neighbor_matrix = np.zeros((max_num_object, max_num_object))
	neighbor_matrix[:num_visible_object, :num_visible_object] = (dist_xy<neighbor_distance).astype(int)

	now_all_object_id = set([val for x in range(pra_start_ind, pra_end_ind) for val in pra_now_dict[x].keys()])
	non_visible_object_id_list = list(now_all_object_id - set(visible_object_id_list))
	num_non_visible_object = len(non_visible_object_id_list)
	
	# for all history frames(6) or future frames(6), we only choose the objects listed in visible_object_id_list
	object_feature_list = []
	# non_visible_object_feature_list = []
	for frame_ind in range(pra_start_ind, pra_end_ind):	
		# we add mark "1" to the end of each row to indicate that this row exists, using list(pra_now_dict[frame_ind][obj_id])+[1] 
		# -mean_xy is used to zero_centralize data
		# now_frame_feature_dict = {obj_id : list(pra_now_dict[frame_ind][obj_id]-mean_xy)+[1] for obj_id in pra_now_dict[frame_ind] if obj_id in visible_object_id_list}
		now_frame_feature_dict = {obj_id : (list(pra_now_dict[frame_ind][obj_id]-mean_xy)+[1] if obj_id in visible_object_id_list else list(pra_now_dict[frame_ind][obj_id]-mean_xy)+[0]) for obj_id in pra_now_dict[frame_ind] }
		# if the current object is not at this frame, we return all 0s by using dict.get(_, np.zeros(11))
		now_frame_feature = np.array([now_frame_feature_dict.get(vis_id, np.zeros(total_feature_dimension)) for vis_id in visible_object_id_list+non_visible_object_id_list])
		object_feature_list.append(now_frame_feature)

	# object_feature_list has shape of (frame#, object#, 11) 11 = 10features + 1mark
	object_feature_list = np.array(object_feature_list)
	
	# object feature with a shape of (frame#, object#, 11) -> (object#, frame#, 11)
	object_frame_feature = np.zeros((max_num_object, pra_end_ind-pra_start_ind, total_feature_dimension))
	
	# np.transpose(object_feature_list, (1,0,2))
	object_frame_feature[:num_visible_object+num_non_visible_object] = np.transpose(object_feature_list, (1,0,2))
	
	return object_frame_feature, neighbor_matrix, m_xy

def generate_train_data(pra_file_path):
	'''
	Read data from $pra_file_path, and split data into clips with $total_frames length. 
	Return: feature and adjacency_matrix
		feture: (N, C, T, V) 
			N is the number of training data 
			C is the dimension of features, 10raw_feature + 1mark(valid data or not)
			T is the temporal length of the data. history_frames + future_frames
			V is the maximum number of objects. zero-padding for less objects. 
	'''
	now_dict = get_frame_instance_dict(pra_file_path)
	frame_id_set = sorted(set(now_dict.keys()))

	all_feature_list = []
	all_adjacency_list = []
	all_mean_list = []
	for start_ind in frame_id_set[:-total_frames+1]:
		start_ind = int(start_ind)
		end_ind = int(start_ind + total_frames)
		observed_last = start_ind + history_frames - 1
		object_frame_feature, neighbor_matrix, mean_xy = process_data(now_dict, start_ind, end_ind, observed_last)

		all_feature_list.append(object_frame_feature)
		all_adjacency_list.append(neighbor_matrix)	
		all_mean_list.append(mean_xy)	

	# (N, V, T, C) --> (N, C, T, V)
	all_feature_list = np.transpose(all_feature_list, (0, 3, 2, 1))
	all_adjacency_list = np.array(all_adjacency_list)
	all_mean_list = np.array(all_mean_list)
	# print(all_feature_list.shape, all_adjacency_list.shape)
	return all_feature_list, all_adjacency_list, all_mean_list

def generate_test_data(pra_file_path):
	now_dict = get_frame_instance_dict(pra_file_path)
	frame_id_set = sorted(set(now_dict.keys()))
	
	all_feature_list = []
	all_adjacency_list = []
	all_mean_list = []
	# get all start frame id
	start_frame_id_list = frame_id_set[::history_frames]
	for start_ind in start_frame_id_list:
		start_ind = int(start_ind)
		end_ind = int(start_ind + history_frames)
		observed_last = start_ind + history_frames - 1
		# print(start_ind, end_ind)
		object_frame_feature, neighbor_matrix, mean_xy = process_data(now_dict, start_ind, end_ind, observed_last)

		all_feature_list.append(object_frame_feature)
		all_adjacency_list.append(neighbor_matrix)	
		all_mean_list.append(mean_xy)

	# (N, V, T, C) --> (N, C, T, V)
	all_feature_list = np.transpose(all_feature_list, (0, 3, 2, 1))
	all_adjacency_list = np.array(all_adjacency_list)
	all_mean_list = np.array(all_mean_list)
	# print(all_feature_list.shape, all_adjacency_list.shape)
	return all_feature_list, all_adjacency_list, all_mean_list

def generate_data(pra_file_path_list, pra_is_train=True):
	all_data = []
	all_adjacency = []
	all_mean_xy = []
	for file_path in pra_file_path_list:
		if pra_is_train:
			now_data, now_adjacency, now_mean_xy = generate_train_data(file_path)
		else:
			now_data, now_adjacency, now_mean_xy = generate_test_data(file_path)
		all_data.extend(now_data)
		all_adjacency.extend(now_adjacency)
		all_mean_xy.extend(now_mean_xy)

	all_data = np.array(all_data) #(N, C, T, V)=(5010, 11, 12, 70) Train
	all_adjacency = np.array(all_adjacency) #(5010, 70, 70) Train
	all_mean_xy = np.array(all_mean_xy) #(5010, 2) Train

	# Train (N, C, T, V)=(5010, 11, 12, 70), (5010, 70, 70), (5010, 2)
	# Test (N, C, T, V)=(415, 11, 6, 70), (415, 70, 70), (415, 2)
	print(np.shape(all_data), np.shape(all_adjacency), np.shape(all_mean_xy))

	# save training_data and trainjing_adjacency into a file.
	if pra_is_train:
		save_path = 'train_data.pkl'
	else:
		save_path = 'test_data.pkl'
	with open(save_path, 'wb') as writer:
		pickle.dump([all_data, all_adjacency, all_mean_xy], writer)

class DenseNormalGamma(nn.Module):
    def __init__(self, in_channels, num_tasks=1):
        super(DenseNormalGamma, self).__init__()
        # Number of output tasks (typically 1 for each predicted variable)
        self.num_tasks = num_tasks
        
        # Layers to compute the four Normal-Gamma parameters: gamma, nu, alpha, beta
        self.fc = nn.Linear(in_channels, num_tasks * 4)  # Output 4 parameters per task (gamma, nu, alpha, beta)
        
        # Activation functions
        self.softplus = nn.Softplus()  # Ensure positive parameters (nu, alpha, beta)
        
    def forward(self, x):
        # Get raw outputs for gamma, nu, alpha, beta
        params = self.fc(x)
        # Split the output into gamma, nu, alpha, beta for each task
        gamma, nu, alpha, beta = torch.chunk(params, 4, dim=-1)
        
        # Apply Softplus to ensure positive values for nu, alpha, beta
        nu = self.softplus(nu)
        alpha = self.softplus(alpha)
        beta = self.softplus(beta)
        
        return gamma, nu, alpha, beta

class TrajectoryUncertaintyPrediction(nn.Module):
    def __init__(self, emb_dims):
        super(TrajectoryUncertaintyPrediction, self).__init__()
        self.emb_dims = emb_dims
        
        # Define the evidential layer for uncertainty prediction
        self.evidential = DenseNormalGamma(emb_dims, num_tasks=6)  

        # Pose regressor (predict the trajectory from input data)
        self.pose_regressor = nn.Sequential(
            nn.Linear(2880, self.emb_dims // 2),  # Change input size to 2880
            nn.LayerNorm(self.emb_dims // 2),
            nn.ReLU(),
            nn.Linear(self.emb_dims // 2, self.emb_dims // 4),
            nn.LayerNorm(self.emb_dims // 4),
            nn.ReLU(),
            nn.Linear(self.emb_dims // 4, 64),  # Output size: 64
        )

        
        # No change needed in `regressor`
        self.regressor = nn.Sequential(
            nn.Linear(64 + 4, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Linear(64, self.emb_dims),
        )




    def forward(self, src_embedding, tgt_embedding):
        #print("forz")
        # Reshape embeddings for concatenation
        src_embedding = src_embedding.contiguous().view(src_embedding.size(0), -1)  # Flatten to [batch_size, features]
        tgt_embedding = tgt_embedding.contiguous().view(tgt_embedding.size(0), -1)  # Flatten to [batch_size, features]
        
        # Debugging: Print reshaped shapes
        # print(f"Reshaped src_embedding shape: {src_embedding.shape}")
        # print(f"Reshaped tgt_embedding shape: {tgt_embedding.shape}")

        # Combine embeddings
        embedding = torch.cat((src_embedding, tgt_embedding), dim=1)  # Shape: (batch_size, emb_dims * 2)
        #print(f"Combined embedding shape: {embedding.shape}")
    
        # Pose regressor output
        predicted_trajectory = self.pose_regressor(embedding)  # Shape: (batch_size, emb_dims // 8)
        #print(f"Predicted trajectory shape: {predicted_trajectory.shape}")
    
        # Uncertainty prediction
        uncertainty_params= self.evidential(predicted_trajectory)  # Shapes: (batch_size, num_tasks)
        # uncertainty_params = torch.cat((gamma, nu, alpha, beta), dim=1)  # Shape: (batch_size, 4)
        # print(f"Uncertainty parameters shape: {uncertainty_params.shape}")
    
        # # Combine features
        # combined_features = torch.cat((predicted_trajectory, uncertainty_params), dim=1)  # Shape: (batch_size, (emb_dims // 8) + 4)
        # print(f"Combined features shape: {combined_features.shape}")
    
    

        return  uncertainty_params

import torch

import torch.nn as nn

import numpy as np

import torch.nn.functional as F

from torch.autograd import Variable

class Model(nn.Module):
    def __init__(self, in_channels, graph_args, edge_importance_weighting, **kwargs):
        super().__init__()

        # load graph
        self.graph = Graph(**graph_args)
        A = np.ones((graph_args['max_hop'] + 1, graph_args['num_node'], graph_args['num_node']))

        # build networks
        spatial_kernel_size = np.shape(A)[0]
        temporal_kernel_size = 5  # 9 #5 # 3
        kernel_size = (temporal_kernel_size, spatial_kernel_size)

        # best
        self.st_gcn_networks = nn.ModuleList((
            nn.BatchNorm2d(in_channels),
            Graph_Conv_Block(in_channels, 64, kernel_size, 1, residual=True),
            Graph_Conv_Block(64, 64, kernel_size, 1),
            Graph_Conv_Block(64, 64, kernel_size, 1),
        ))

        # initialize parameters for edge importance weighting
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList(
                [nn.Parameter(torch.ones(np.shape(A))) for i in self.st_gcn_networks]
            )
        else:
            self.edge_importance = [1] * len(self.st_gcn_networks)

        self.num_node = num_node = self.graph.num_node
        self.out_dim_per_node = out_dim_per_node = 2  # (x, y) coordinate
        self.seq2seq_car = Seq2Seq(input_size=(64), hidden_size=out_dim_per_node, num_layers=2, dropout=0.5, isCuda=True)
        self.seq2seq_human = Seq2Seq(input_size=(64), hidden_size=out_dim_per_node, num_layers=2, dropout=0.5, isCuda=True)
        self.seq2seq_bike = Seq2Seq(input_size=(64), hidden_size=out_dim_per_node, num_layers=2, dropout=0.5, isCuda=True)
        self.trajectory_uncertainty = TrajectoryUncertaintyPrediction(emb_dims=64)


    def reshape_for_lstm(self, feature):
        # prepare for skeleton prediction model
        '''
        N: batch_size
        C: channel
        T: time_step
        V: nodes
        '''
        N, C, T, V = feature.size()
        now_feat = feature.permute(0, 3, 2, 1).contiguous()  # to (N, V, T, C)
        now_feat = now_feat.view(N * V, T, C)
        return now_feat

    def reshape_from_lstm(self, predicted):
        # predicted (N*V, T, C)
        NV, T, C = predicted.size()
        now_feat = predicted.view(-1, self.num_node, T, self.out_dim_per_node)  # (N, T, V, C) -> (N, C, T, V) [(N, V, T, C)]
        now_feat = now_feat.permute(0, 3, 2, 1).contiguous()  # (N, C, T, V)
        return now_feat

    def forward(self, pra_x, pra_A, pra_pred_length, pra_teacher_forcing_ratio=0, pra_teacher_location=None):
        x = pra_x
        # Forward pass through the GCN layers
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            if type(gcn) is nn.BatchNorm2d:
                x = gcn(x)
            else:
                x, _ = gcn(x, pra_A + importance)

        # Prepare for seq2seq LSTM model
        graph_conv_feature = self.reshape_for_lstm(x)
        last_position = self.reshape_for_lstm(pra_x[:, :2])  # (N, C, T, V)[:, :2] -> (N, T, V*2)

        if pra_teacher_forcing_ratio > 0 and pra_teacher_location is not None:
            pra_teacher_location = self.reshape_for_lstm(pra_teacher_location)

        # Now predict car, human, and bike with the seq2seq model
        now_predict_car, mean_car, var_car = self.seq2seq_car(
            in_data=graph_conv_feature, last_location=last_position[:,-1:,:], pred_length=pra_pred_length, teacher_forcing_ratio=pra_teacher_forcing_ratio, teacher_location=pra_teacher_location
        )
        now_predict_car = self.reshape_from_lstm(now_predict_car)  # (N, C, T, V)
        mean_car = self.reshape_from_lstm(mean_car)  # (N, T, V)
        var_car = self.reshape_from_lstm(var_car)  # (N, T, V)

        now_predict_human, mean_human, var_human = self.seq2seq_human(
            in_data=graph_conv_feature,
            last_location=last_position[:, -1:, :],
            pred_length=pra_pred_length,
            teacher_forcing_ratio=pra_teacher_forcing_ratio,
            teacher_location=pra_teacher_location
        )
        now_predict_human = self.reshape_from_lstm(now_predict_human)  # (N, C, T, V)
        mean_human = self.reshape_from_lstm(mean_human)  # (N, T, V)
        var_human = self.reshape_from_lstm(var_human)  # (N, T, V)

        now_predict_bike, mean_bike, var_bike = self.seq2seq_bike(
            in_data=graph_conv_feature,
            last_location=last_position[:, -1:, :],
            pred_length=pra_pred_length,
            teacher_forcing_ratio=pra_teacher_forcing_ratio,
            teacher_location=pra_teacher_location
        )
        now_predict_bike = self.reshape_from_lstm(now_predict_bike)  # (N, C, T, V)
        mean_bike = self.reshape_from_lstm(mean_bike)  # (N, T, V)
        var_bike = self.reshape_from_lstm(var_bike)  # (N, T, V)

        # Combine the predictions
        now_predict = (now_predict_car + now_predict_human + now_predict_bike) / 3.
        
        # Combine the uncertainty parameters (mean and variance) if needed
        mean = (mean_car + mean_human + mean_bike) / 3.
        var = (var_car + var_human + var_bike) / 3.
        uncertainty_val = self.trajectory_uncertainty(now_predict, pra_teacher_location)
        
        # Return both the predictions and the uncertainty parameters
        return now_predict, mean, var, uncertainty_val

import os

import sys

import numpy as np

import random

import pickle

import torch

import torch.nn as nn

import torch.optim as optim

import torch.nn.functional as F

from torchvision import datasets, transforms

import time

class Feeder(torch.utils.data.Dataset):
	""" Feeder for skeleton-based action recognition
	Arguments:
		data_path: the path to '.npy' data, the shape of data should be (N, C, T, V, M)
	"""

	def __init__(self, data_path, graph_args={}, train_val_test='train'):
		'''
		train_val_test: (train, val, test)
		'''
		self.data_path = data_path
		self.load_data()

		total_num = len(self.all_feature)
		# equally choose validation set
		train_id_list = list(np.linspace(0, total_num-1, int(total_num*0.8)).astype(int))
		val_id_list = list(set(list(range(total_num))) - set(train_id_list))

		# # last 20% data as validation set
		self.train_val_test = train_val_test

		if train_val_test.lower() == 'train':
			self.all_feature = self.all_feature[train_id_list]
			self.all_adjacency = self.all_adjacency[train_id_list]
			self.all_mean_xy = self.all_mean_xy[train_id_list]
		elif train_val_test.lower() == 'val':
			self.all_feature = self.all_feature[val_id_list]
			self.all_adjacency = self.all_adjacency[val_id_list]
			self.all_mean_xy = self.all_mean_xy[val_id_list]

		self.graph = Graph(**graph_args) #num_node = 120,max_hop = 1

	def load_data(self):
		with open(self.data_path, 'rb') as reader:
			# Training (N, C, T, V)=(5010, 11, 12, 120), (5010, 120, 120), (5010, 2)
			[self.all_feature, self.all_adjacency, self.all_mean_xy]= pickle.load(reader)
			

	def __len__(self):
		return len(self.all_feature)

	def __getitem__(self, idx):
		# C = 11: [frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading] + [mask]
		now_feature = self.all_feature[idx].copy() # (C, T, V) = (11, 12, 120)
		now_mean_xy = self.all_mean_xy[idx].copy() # (2,) = (x, y) 

		if self.train_val_test.lower() == 'train' and np.random.random()>0.5:
			angle = 2 * np.pi * np.random.random()
			sin_angle = np.sin(angle)
			cos_angle = np.cos(angle)

			angle_mat = np.array(
				[[cos_angle, -sin_angle],
				[sin_angle, cos_angle]])

			xy = now_feature[3:5, :, :]
			num_xy = np.sum(xy.sum(axis=0).sum(axis=0) != 0) # get the number of valid data

			# angle_mat: (2, 2), xy: (2, 12, 120)
			out_xy = np.einsum('ab,btv->atv', angle_mat, xy)
			now_mean_xy = np.matmul(angle_mat, now_mean_xy)
			xy[:,:,:num_xy] = out_xy[:,:,:num_xy]

			now_feature[3:5, :, :] = xy

		now_adjacency = self.graph.get_adjacency(self.all_adjacency[idx])
		now_A = self.graph.normalize_adjacency(now_adjacency)
		
		return now_feature, now_A, now_mean_xy

import argparse

import os

import sys

import numpy as np

import torch

import torch.optim as optim

from datetime import datetime

import random

import itertools

def seed_torch(seed=0):
	random.seed(seed)
	os.environ['PYTHONHASHSEED'] = str(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	torch.cuda.manual_seed(seed)
	torch.cuda.manual_seed_all(seed) # if you are using multi-GPU.
	torch.backends.cudnn.benchmark = False
	torch.backends.cudnn.deterministic = True

def my_print(pra_content):
	with open(log_file, 'a') as writer:
		print(pra_content)
		writer.write(pra_content+'\n')

def display_result(pra_results, pra_pref='Train_epoch'):
	all_overall_sum_list, all_overall_num_list = pra_results
	overall_sum_time = np.sum(all_overall_sum_list**0.5, axis=0)
	overall_num_time = np.sum(all_overall_num_list, axis=0)
	overall_loss_time = (overall_sum_time / overall_num_time) 
	overall_log = '|{}|[{}] All_All: {}'.format(datetime.now(), pra_pref, ' '.join(['{:.3f}'.format(x) for x in list(overall_loss_time) + [np.sum(overall_loss_time)]]))
	my_print(overall_log)
	return overall_loss_time

def my_save_model(pra_model, pra_epoch):
	path = '{}/model_epoch_{:04}.pt'.format(work_dir, pra_epoch)
	torch.save(
		{
			'xin_graph_seq2seq_model': pra_model.state_dict(),
		}, 
		path)
	print('Successfull saved to {}'.format(path))

def my_load_model(pra_model, pra_path):
	checkpoint = torch.load(pra_path)
	pra_model.load_state_dict(checkpoint['xin_graph_seq2seq_model'])
	print('Successfull loaded from {}'.format(pra_path))
	return pra_model

def data_loader(pra_path, pra_batch_size=128, pra_shuffle=False, pra_drop_last=False, train_val_test='train'):
	feeder = Feeder(data_path=pra_path, graph_args=graph_args, train_val_test=train_val_test)
	loader = torch.utils.data.DataLoader(
		dataset=feeder,
		batch_size=pra_batch_size,
		shuffle=pra_shuffle,
		drop_last=pra_drop_last, 
		num_workers=10,
		)
	return loader

def preprocess_data(pra_data, pra_rescale_xy):
	# pra_data: (N, C, T, V)
	# C = 11: [frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading] + [mask]	
	feature_id = [3, 4, 9, 10]
	ori_data = pra_data[:,feature_id].detach()
	data = ori_data.detach().clone()

	new_mask = (data[:, :2, 1:]!=0) * (data[:, :2, :-1]!=0) 
	data[:, :2, 1:] = (data[:, :2, 1:] - data[:, :2, :-1]).float() * new_mask.float()
	data[:, :2, 0] = 0	

	# # small vehicle: 1, big vehicles: 2, pedestrian 3, bicycle: 4, others: 5
	object_type = pra_data[:,2:3]

	data = data.float().to(dev)
	ori_data = ori_data.float().to(dev)
	object_type = object_type.to(dev) #type
	data[:,:2] = data[:,:2] / pra_rescale_xy

	return data, ori_data, object_type

def compute_RMSE(pra_pred, pra_GT, pra_mask, pra_error_order=2):
	pred = pra_pred * pra_mask # (N, C, T, V)=(N, 2, 6, 120)
	GT = pra_GT * pra_mask # (N, C, T, V)=(N, 2, 6, 120)
	
	x2y2 = torch.sum(torch.abs(pred - GT)**pra_error_order, dim=1) # x^2+y^2, (N, C, T, V)->(N, T, V)=(N, 6, 120)
	overall_sum_time = x2y2.sum(dim=-1) # (N, T, V) -> (N, T)=(N, 6)
	overall_mask = pra_mask.sum(dim=1).sum(dim=-1) # (N, C, T, V) -> (N, T)=(N, 6)
	overall_num = overall_mask 

	return overall_sum_time, overall_num, x2y2

def train_model(pra_model, pra_data_loader, pra_optimizer, pra_epoch_log):
	# pra_model.to(dev)
	pra_model.train()
	rescale_xy = torch.ones((1,2,1,1)).to(dev)
	rescale_xy[:,0] = max_x
	rescale_xy[:,1] = max_y

	# train model using training data
	for iteration, (ori_data, A, _) in enumerate(pra_data_loader):
		# print(iteration, ori_data.shape, A.shape)
		# ori_data: (N, C, T, V)
		# C = 11: [frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading] + [mask]
		data, no_norm_loc_data, object_type = preprocess_data(ori_data, rescale_xy)
		for now_history_frames in range(1, data.shape[-2]):
			input_data = data[:,:,:now_history_frames,:] # (N, C, T, V)=(N, 4, 6, 120)
			output_loc_GT = data[:,:2,now_history_frames:,:] # (N, C, T, V)=(N, 2, 6, 120)
			output_mask = data[:,-1:,now_history_frames:,:] # (N, C, T, V)=(N, 1, 6, 120)
			
			A = A.float().to(dev)
		
			predicted = pra_model(pra_x=input_data, pra_A=A, pra_pred_length=output_loc_GT.shape[-2], pra_teacher_forcing_ratio=0, pra_teacher_location=output_loc_GT) # (N, C, T, V)=(N, 2, 6, 120)
			
			########################################################
			# Compute loss for training
			########################################################
			# We use abs to compute loss to backward update weights
			# (N, T), (N, T)
			overall_sum_time, overall_num, _ = compute_RMSE(predicted, output_loc_GT, output_mask, pra_error_order=1)
			# overall_loss
			total_loss = torch.sum(overall_sum_time) / torch.max(torch.sum(overall_num), torch.ones(1,).to(dev)) #(1,)

			now_lr = [param_group['lr'] for param_group in pra_optimizer.param_groups][0]
			my_print('|{}|{:>20}|\tIteration:{:>5}|\tLoss:{:.8f}|lr: {}|'.format(datetime.now(), pra_epoch_log, iteration, total_loss.data.item(),now_lr))
			
			pra_optimizer.zero_grad()
			total_loss.backward()
			pra_optimizer.step()

def val_model(pra_model, pra_data_loader):
	# pra_model.to(dev)
	pra_model.eval()
	rescale_xy = torch.ones((1,2,1,1)).to(dev)
	rescale_xy[:,0] = max_x
	rescale_xy[:,1] = max_y
	all_overall_sum_list = []
	all_overall_num_list = []

	all_car_sum_list = []
	all_car_num_list = []
	all_human_sum_list = []
	all_human_num_list = []
	all_bike_sum_list = []
	all_bike_num_list = []
	# train model using training data
	for iteration, (ori_data, A, _) in enumerate(pra_data_loader):
		# data: (N, C, T, V)
		# C = 11: [frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading] + [mask]
		data, no_norm_loc_data, _ = preprocess_data(ori_data, rescale_xy)

		for now_history_frames in range(6, 7):
			input_data = data[:,:,:now_history_frames,:] # (N, C, T, V)=(N, 4, 6, 120)
			output_loc_GT = data[:,:2,now_history_frames:,:] # (N, C, T, V)=(N, 2, 6, 120)
			output_mask = data[:,-1:,now_history_frames:,:] # (N, C, T, V)=(N, 1, 6, 120)

			ori_output_loc_GT = no_norm_loc_data[:,:2,now_history_frames:,:]
			ori_output_last_loc = no_norm_loc_data[:,:2,now_history_frames-1:now_history_frames,:]

			# for category
			cat_mask = ori_data[:,2:3, now_history_frames:, :] # (N, C, T, V)=(N, 1, 6, 120)
			
			A = A.float().to(dev)
			predicted = pra_model(pra_x=input_data, pra_A=A, pra_pred_length=output_loc_GT.shape[-2], pra_teacher_forcing_ratio=0, pra_teacher_location=output_loc_GT) # (N, C, T, V)=(N, 2, 6, 120)
			########################################################
			# Compute details for training
			########################################################
			predicted = predicted*rescale_xy
			# output_loc_GT = output_loc_GT*rescale_xy

			for ind in range(1, predicted.shape[-2]):
				predicted[:,:,ind] = torch.sum(predicted[:,:,ind-1:ind+1], dim=-2)
			predicted += ori_output_last_loc

			### overall dist
			# overall_sum_time, overall_num, x2y2 = compute_RMSE(predicted, output_loc_GT, output_mask)		
			overall_sum_time, overall_num, x2y2 = compute_RMSE(predicted, ori_output_loc_GT, output_mask)		
			# all_overall_sum_list.extend(overall_sum_time.detach().cpu().numpy())
			all_overall_num_list.extend(overall_num.detach().cpu().numpy())
			# x2y2 (N, 6, 39)
			now_x2y2 = x2y2.detach().cpu().numpy()
			now_x2y2 = now_x2y2.sum(axis=-1)
			all_overall_sum_list.extend(now_x2y2)

			### car dist
			car_mask = (((cat_mask==1)+(cat_mask==2))>0).float().to(dev)
			car_mask = output_mask * car_mask
			car_sum_time, car_num, car_x2y2 = compute_RMSE(predicted, ori_output_loc_GT, car_mask)		
			all_car_num_list.extend(car_num.detach().cpu().numpy())
			# x2y2 (N, 6, 39)
			car_x2y2 = car_x2y2.detach().cpu().numpy()
			car_x2y2 = car_x2y2.sum(axis=-1)
			all_car_sum_list.extend(car_x2y2)

			### human dist
			human_mask = (cat_mask==3).float().to(dev)
			human_mask = output_mask * human_mask
			human_sum_time, human_num, human_x2y2 = compute_RMSE(predicted, ori_output_loc_GT, human_mask)		
			all_human_num_list.extend(human_num.detach().cpu().numpy())
			# x2y2 (N, 6, 39)
			human_x2y2 = human_x2y2.detach().cpu().numpy()
			human_x2y2 = human_x2y2.sum(axis=-1)
			all_human_sum_list.extend(human_x2y2)

			### bike dist
			bike_mask = (cat_mask==4).float().to(dev)
			bike_mask = output_mask * bike_mask
			bike_sum_time, bike_num, bike_x2y2 = compute_RMSE(predicted, ori_output_loc_GT, bike_mask)		
			all_bike_num_list.extend(bike_num.detach().cpu().numpy())
			# x2y2 (N, 6, 39)
			bike_x2y2 = bike_x2y2.detach().cpu().numpy()
			bike_x2y2 = bike_x2y2.sum(axis=-1)
			all_bike_sum_list.extend(bike_x2y2)

	
	result_car = display_result([np.array(all_car_sum_list), np.array(all_car_num_list)], pra_pref='car')
	result_human = display_result([np.array(all_human_sum_list), np.array(all_human_num_list)], pra_pref='human')
	result_bike = display_result([np.array(all_bike_sum_list), np.array(all_bike_num_list)], pra_pref='bike')

	result = 0.20*result_car + 0.58*result_human + 0.22*result_bike
	overall_log = '|{}|[{}] All_All: {}'.format(datetime.now(), 'WS', ' '.join(['{:.3f}'.format(x) for x in list(result) + [np.sum(result)]]))
	my_print(overall_log)

	all_overall_sum_list = np.array(all_overall_sum_list)
	all_overall_num_list = np.array(all_overall_num_list)
	return all_overall_sum_list, all_overall_num_list

def test_model(pra_model, pra_data_loader):
	# pra_model.to(dev)
	pra_model.eval()
	rescale_xy = torch.ones((1,2,1,1)).to(dev)
	rescale_xy[:,0] = max_x
	rescale_xy[:,1] = max_y
	all_overall_sum_list = []
	all_overall_num_list = []
	with open(test_result_file, 'w') as writer:
		# train model using training data
		for iteration, (ori_data, A, mean_xy) in enumerate(pra_data_loader):
			# data: (N, C, T, V)
			# C = 11: [frame_id, object_id, object_type, position_x, position_y, position_z, object_length, pbject_width, pbject_height, heading] + [mask]
			data, no_norm_loc_data, _ = preprocess_data(ori_data, rescale_xy)
			input_data = data[:,:,:history_frames,:] # (N, C, T, V)=(N, 4, 6, 120)
			output_mask = data[:,-1,-1,:] # (N, V)=(N, 120)
			# print(data.shape, A.shape, mean_xy.shape, input_data.shape)

			ori_output_last_loc = no_norm_loc_data[:,:2,history_frames-1:history_frames,:]
		
			A = A.float().to(dev)
			predicted = pra_model(pra_x=input_data, pra_A=A, pra_pred_length=future_frames, pra_teacher_forcing_ratio=0, pra_teacher_location=None) # (N, C, T, V)=(N, 2, 6, 120)
			predicted = predicted *rescale_xy 

			for ind in range(1, predicted.shape[-2]):
				predicted[:,:,ind] = torch.sum(predicted[:,:,ind-1:ind+1], dim=-2)
			predicted += ori_output_last_loc

			now_pred = predicted.detach().cpu().numpy() # (N, C, T, V)=(N, 2, 6, 120)
			now_mean_xy = mean_xy.detach().cpu().numpy() # (N, 2)
			now_ori_data = ori_data.detach().cpu().numpy() # (N, C, T, V)=(N, 11, 6, 120)
			now_mask = now_ori_data[:, -1, -1, :] # (N, V)
			
			now_pred = np.transpose(now_pred, (0, 2, 3, 1)) # (N, T, V, 2)
			now_ori_data = np.transpose(now_ori_data, (0, 2, 3, 1)) # (N, T, V, 11)
			
			# print(now_pred.shape, now_mean_xy.shape, now_ori_data.shape, now_mask.shape)

			for n_pred, n_mean_xy, n_data, n_mask in zip(now_pred, now_mean_xy, now_ori_data, now_mask):
				# (6, 120, 2), (2,), (6, 120, 11), (120, )
				num_object = np.sum(n_mask).astype(int)
				# only use the last time of original data for ids (frame_id, object_id, object_type)
				# (6, 120, 11) -> (num_object, 3)
				n_dat = n_data[-1, :num_object, :3].astype(int)
				for time_ind, n_pre in enumerate(n_pred[:, :num_object], start=1):
					# (120, 2) -> (n, 2)
					# print(n_dat.shape, n_pre.shape)
					for info, pred in zip(n_dat, n_pre+n_mean_xy):
						information = info.copy()
						information[0] = information[0] + time_ind
						result = ' '.join(information.astype(str)) + ' ' + ' '.join(pred.astype(str)) + '\n'
						# print(result)
						writer.write(result)

def run_trainval(pra_model, pra_traindata_path, pra_testdata_path):
	loader_train = data_loader(pra_traindata_path, pra_batch_size=batch_size_train, pra_shuffle=True, pra_drop_last=True, train_val_test='train')
	loader_test = data_loader(pra_testdata_path, pra_batch_size=batch_size_train, pra_shuffle=True, pra_drop_last=True, train_val_test='all')

	# evaluate on testing data (observe 5 frame and predict 1 frame)
	loader_val = data_loader(pra_traindata_path, pra_batch_size=batch_size_val, pra_shuffle=False, pra_drop_last=False, train_val_test='val') 
	
	optimizer = optim.Adam(
		[{'params':model.parameters()},],) # lr = 0.0001)
		
	for now_epoch in range(total_epoch):
		all_loader_train = itertools.chain(loader_train, loader_test)
		
		my_print('#######################################Train')
		train_model(pra_model, all_loader_train, pra_optimizer=optimizer, pra_epoch_log='Epoch:{:>4}/{:>4}'.format(now_epoch, total_epoch))
		
		my_save_model(pra_model, now_epoch)

		my_print('#######################################Test')
		display_result(
			val_model(pra_model, loader_val),
			pra_pref='{}_Epoch{}'.format('Test', now_epoch)
		)

def run_test(pra_model, pra_data_path):
	loader_test = data_loader(pra_data_path, pra_batch_size=batch_size_test, pra_shuffle=False, pra_drop_last=False, train_val_test='test')
	test_model(pra_model, loader_test)

import os

import numpy as np

def evaluation(frame_data_result, frame_data_gt, consider_peds):

    predict_len = 6
    sequence_count = 0
    vehicle_coe = 0.2
    pedestrian_coe = 0.58
    bicycle_coe = 0.22
    miss_error = 100

    vehicle_error = []
    pedestrian_error = []
    bicycle_error = []
    vehicle_final_error = []
    pedestrian_final_error = []
    bicycle_final_error = []

    for i in range(0, len(frame_data_result) - predict_len + 1, predict_len):
        current_consider_ped = consider_peds[sequence_count]
        sequence_count += 1
        for j in range(i, i + predict_len):
            for ped_gt in frame_data_gt[j]:
                if int(ped_gt[0]) in current_consider_ped:
                    if ped_gt[1] == 5:
                        continue
                    error = miss_error
                    for ped_res in frame_data_result[j]:
                        if int(ped_res[0]) == int(ped_gt[0]):
                            error = distance([ped_gt[2], ped_gt[3]], [ped_res[2], ped_res[3]])
                            break
                    if ped_gt[1] == 1 or ped_gt[1] == 2:
                        vehicle_error.append(error)
                        if j == i + predict_len - 1:
                            vehicle_final_error.append(error)
                    elif ped_gt[1] == 3:
                        pedestrian_error.append(error)
                        if j == i + predict_len - 1:
                            pedestrian_final_error.append(error)
                    elif ped_gt[1] == 4:
                        bicycle_error.append(error)
                        if j == i + predict_len - 1:
                            bicycle_final_error.append(error)

    vehicle_mean_error = sum(vehicle_error) / len(vehicle_error) if vehicle_error else float('inf')
    pedestrian_mean_error = sum(pedestrian_error) / len(pedestrian_error) if pedestrian_error else float('inf')
    bicycle_mean_error = sum(bicycle_error) / len(bicycle_error) if bicycle_error else float('inf')
    
    vehicle_final_error = sum(vehicle_final_error) / len(vehicle_final_error) if vehicle_final_error else float('inf')
    pedestrian_final_error = sum(pedestrian_final_error) / len(pedestrian_final_error) if pedestrian_final_error else float('inf')
    bicycle_final_error = sum(bicycle_final_error) / len(bicycle_final_error) if bicycle_final_error else float('inf')
    
    WSADE = vehicle_mean_error * vehicle_coe + pedestrian_mean_error * pedestrian_coe + bicycle_mean_error * bicycle_coe
    WSFDE = vehicle_final_error * vehicle_coe + pedestrian_final_error * pedestrian_coe + bicycle_final_error * bicycle_coe

    print('WSADE:', WSADE)
    print('ADEv, ADEp, ADEb:', vehicle_mean_error, pedestrian_mean_error, bicycle_mean_error)
    print('WSFDE:', WSFDE)
    print('FDEv, FDEp, FDEb:', vehicle_final_error, pedestrian_final_error, bicycle_final_error)

    return (WSADE, vehicle_mean_error, pedestrian_mean_error, bicycle_mean_error,
            WSFDE, vehicle_final_error, pedestrian_final_error, bicycle_final_error)

def readConsiderObjects(filename):
    print('Load file: ', filename)
    consider_peds = []
    with open(filename, 'r') as file_to_read:
        while True:
            lines = file_to_read.readline()
            if not lines:
                break
            curLine = lines.strip().split(" ")
            intLine = list(map(int, curLine))
            consider_peds.append(intLine)
    return consider_peds

def readTrajectory(filename):

    print('Load file: ', filename)
    raw_data = []
    with open(filename, 'r') as file_to_read:
        while True:
            lines = file_to_read.readline()
            if not lines:
                break
            timestamp, id, type, x, y = [float(i) for i in lines.split()]
            raw_data.append((timestamp, id, type, x, y))

    frameList = []
    for i in range(len(raw_data)):
        if raw_data[i][0] not in frameList:
            frameList.append(raw_data[i][0])

    counter = 0
    frame_data = []
    for ind, frame in enumerate(frameList):
        pedsInFrame = []
        for r in range(counter, len(raw_data)):
            row = raw_data[r]
            if row[0] == frame:
                pedsInFrame.append([row[1], row[2], row[3], row[4]])
                counter += 1
            else:
                break
        frame_data.append(pedsInFrame)

    return frame_data

def distance(pos1, pos2):
    return np.sqrt(pow(pos1[0] - pos2[0], 2) + pow(pos1[1] - pos2[1], 2))
