import torch
import numpy
from typing import NamedTuple
from utils.boolmask import mask_long2bool, mask_long_scatter

v_max = 10
#p_prop = 39
#p_trans = 37
#h_UAV = 100
#eta = 1
d_UAV = 0
t_H = 5

h_UAV = 50
p_prop = 30 #39
p_trans = 15 #37
eta = 0.8


class StateCVRP(NamedTuple):
    # Fixed input
    coords: torch.Tensor  # Depot + loc
    demand: torch.Tensor
    n_depot: torch.Tensor

    # If this state contains multiple copies (i.e. beam search) for the same instance, then for memory efficiency
    # the coords and demands tensors are not kept multiple times, so we need to use the ids to index the correct rows.
    ids: torch.Tensor  # Keeps track of original fixed data index of rows
    nearest_depot: torch.Tensor #Nearest depot for earch node
    # State
    prev_a: torch.Tensor
    used_capacity: torch.Tensor
    visited_: torch.Tensor  # Keeps track of nodes that have been visited
    lengths: torch.Tensor
    cur_coord: torch.Tensor
    i: torch.Tensor  # Keeps track of step


    VEHICLE_CAPACITY = 1  # Hardcoded
    drone_capacity = 20

    @property
    def visited(self):
        #if self.visited_.dtype == torch.uint8:
        #    return self.visited_
        #else:
        #    return mask_long2bool(self.visited_, n=self.demand.size(-1))
        return self.visited_

    @property
    def dist(self):
        return (self.coords[:, :, None, :] - self.coords[:, None, :, :]).norm(p=2, dim=-1)

    def __getitem__(self, key):
        assert torch.is_tensor(key) or isinstance(key, slice)  # If tensor, idx all tensors by this tensor:
        return self._replace(
            ids=self.ids[key],
            prev_a=self.prev_a[key],
            used_capacity=self.used_capacity[key],
            visited_=self.visited_[key],
            lengths=self.lengths[key],
            cur_coord=self.cur_coord[key],
        )

    # Warning: cannot override len of NamedTuple, len should be number of fields, not batch size
    # def __len__(self):
    #     return len(self.used_capacity)

    @staticmethod
    def initialize(input, visited_dtype=torch.uint8):
        depot = input['depot'][:,:]
        n_d = input['depot'].size()[1]
        loc = input['loc']
        demand = input['demand']
        batch_size, n_loc, _ = loc.size()
        return StateCVRP(
            coords = torch.cat((depot, loc), -2),
            n_depot = n_d,
            nearest_depot = StateCVRP.calc_nearest_depot(torch.cat((depot, loc), -2), input['depot'].size()[1]),
            demand=demand,
            ids=torch.arange(batch_size, dtype=torch.int64, device=loc.device)[:, None],  # Add steps dimension
            prev_a=torch.zeros(batch_size, 1, dtype=torch.long, device=loc.device),
            used_capacity=demand.new_zeros(batch_size, 1),
            visited_=(  # Visited as mask is easier to understand, as long more memory efficient
                # Keep visited_ with depot so we can scatter efficiently
                torch.zeros(
                    batch_size, 1, n_loc + depot.size(1),
                    dtype=torch.uint8, device=loc.device
                )  
                if visited_dtype == torch.uint8
                else torch.zeros(batch_size, 1, (n_loc + 63) // 64, dtype=torch.int64, device=loc.device)  # Ceil
            ),
            lengths=torch.zeros(batch_size, 1, device=loc.device),
            cur_coord=input['depot'][:, None, :],  # Add step dimension
            i=torch.zeros(1, dtype=torch.int64, device=loc.device)  # Vector with length num_steps
        )

    def get_final_cost(self):
        
        assert self.all_finished()

        return self.lengths + (self.coords[self.ids, 0, :] - self.cur_coord).norm(p=2, dim=-1)

    def update(self, selected):
        
        assert self.i.size(0) == 1, "Can only update if state represents single step"

        # Update the state
        selected = selected[:, None]  # Add dimension for step
        prev_a = selected
        
        cur_coord = self.coords[self.ids, selected]
        lengths = self.lengths + (cur_coord - self.cur_coord).norm(p=2, dim=-1)  # (batch_dim, 1)

        # Increase capacity if depot is not visited, otherwise set to 0
        used_capacity = (self.used_capacity + self.e_U(selected=selected)) * (prev_a >= self.n_depot).float()
        if self.visited_.dtype == torch.uint8:
            # Note: here we do not subtract one as we have to scatter so the first column allows scattering depot
            # Add one dimension since we write a single value
            visited_ = self.visited_.scatter(-1, prev_a[:, :, None], 1)
        else:
            # This works, will not set anything if prev_a -1 == -1 (depot)
            visited_ = mask_long_scatter(self.visited_, prev_a - self.n_depot)

        return self._replace(
            prev_a=prev_a, used_capacity=used_capacity, visited_=visited_,
            lengths=lengths, cur_coord=cur_coord, i=self.i + 1
        )

    def all_finished(self):
        
        return self.visited[:,:, self.n_depot:].all() #self.i.item() >= self.demand.size(-1) and self.visited.all()
    

    def get_finished(self):
        return self.visited[:,:, self.n_depot:].sum(-1) == self.visited[:,:, self.n_depot:].size(-1)

    def get_current_node(self):
        return self.prev_a

    def get_mask(self): #verify this function selected is always set to depot;0
        """
        Gets a (batch_size, n_loc + 1) mask with the feasible actions (0 = depot), depends on already visited and
        remaining capacity. 0 = feasible, 1 = infeasible
        Forbids to visit depot twice in a row, unless all nodes have been visited
        :return:
        """
        
        if self.visited_.dtype == torch.uint8:
            visited_loc = self.visited_[:, :, self.n_depot:]
        else:
            visited_loc = mask_long2bool(self.visited_, n=self.demand.size(-1))

        # For demand steps_dim is inserted by indexing with id, for used_capacity insert node dim for broadcasting
        energ = self.e_S()
        exceeds_cap= ((energ + self.used_capacity[:, :, None]) > self.VEHICLE_CAPACITY)
        # Nodes that cannot be visited are already visited or too much demand to be served now
        mask_loc = visited_loc.to(exceeds_cap.dtype) | exceeds_cap # energy constraint 
        # Cannot visit the depot if just visited and still unserved nodes
        mask_depot = ((self.prev_a < self.n_depot) & ((mask_loc == 0).int().sum(-1) > 0)).repeat(1,self.n_depot)
        #print('-----------mask loc---', self.n_depot) # , mask_loc[:10]
        #print('\n-----------mask depot-----', mask_depot[:10])
        #print('\n---------------mask-----',torch.cat((mask_depot[:, None, :], mask_loc), -1)[:10])
        return torch.cat((mask_depot[:, None, :], mask_loc), -1)

    def construct_solutions(self, actions):
        return actions
 
    def e_S(self):
        dist = torch.zeros(self.coords.size(0), 1, self.coords.size(1)- self.n_depot)
        for i in range(self.coords.size(0)):
            for j in range(0, (self.coords.size(1))- self.n_depot):
                depot = self.nearest_depot[i,0,j].long()
                dist_to_next = numpy.sqrt(pow(self.coords[i,j+1,0]-self.coords[i,self.prev_a[i],0],2)+pow(self.coords[i,j+1,1]-self.coords[i,self.prev_a[i],1],2)) 
                dist_next_to_depot = numpy.sqrt(pow(self.coords[i,j+1,0]-self.coords[i,depot,0],2)+pow(self.coords[i,j+1,1]-self.coords[i,depot,1],2)) 
                dist[i, 0, j] = dist_to_next + dist_next_to_depot
        
        e_F =  p_prop * (dist/(self.drone_capacity*v_max))
        e_h = self.demand[self.ids, :] # * ((eta * p_trans) / (d_UAV + (h_UAV ** 2)))
        return e_F + e_h

    def e_U(self, selected):
        dist = torch.zeros(self.coords.size(0), 1)
        e_h = torch.zeros(self.coords.size(0), 1)
        for i in range(self.coords.size(0)):
            dist[i, 0] = numpy.sqrt(pow(self.coords[i,selected[i],0]-self.coords[i,self.prev_a[i],0],2)+pow(self.coords[i,selected[i],1]-self.coords[i,self.prev_a[i],1],2))
            if (selected[i] >= self.n_depot) : e_h[i, 0] = self.demand[i, selected[i]- self.n_depot] #* ((eta * p_trans) / (d_UAV + (h_UAV ** 2))) 
            else : e_h[i, 0] = 0
        
        e_F =  p_prop * (dist/(self.drone_capacity*v_max))
        return e_F + e_h    
    
    @staticmethod
    def calc_nearest_depot(coords, n_depot):
        nearest_depot = torch.zeros(coords.size(0), 1, coords.size(1) - n_depot)
        dist_to_depots = torch.zeros(coords.size(0), n_depot, coords.size(1) - n_depot)
        for i in range(0,n_depot-1):
            for j in range(n_depot, coords.size(1)):
                dist_to_depots[:,i,j - n_depot] = torch.sqrt(torch.square(torch.sub(coords[:,j,0],coords[:,i,0]))+torch.square(torch.sub(coords[:,j,1],coords[:,i,1])))

        for i in range(coords.size(0)):
            nearest_depot[i] = torch.min(dist_to_depots[i],0).indices
        return nearest_depot

    
