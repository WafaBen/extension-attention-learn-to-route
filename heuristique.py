import torch
import pandas as pd
from utils import load_problem
import numpy

v_max = 10
p_prop = 39
p_trans = 37
h_UAV = 100
eta = 1
d_UAV = 0
t_H = 5

def run():
   file_name = "data/vrp/vrp28_test_seed1234.pkl"
   sum = 0
   for i in range(40,60):
        print('------------------------ Instance :',i,'------------------------------\n\n')
        objects = pd.read_pickle(file_name)[i]
        #print(objects[1])
        objects[1].insert(0, objects[0])
        coords = objects[1]
        objects[2].insert(0, 0)
        demand = objects[2]
        print(demand)
        capacity = objects[3]
        used_capacity = 0
        tour = []
        mask = torch.zeros(len(coords), dtype=torch.bool)# 0 not visited
        mask[0] = True
        prev = 0 # index of last visited element
        selected = 0 # index of selected element
        lengths = 0
        distance = torch.zeros(len(coords), len(coords))
        distance_matrix = torch.zeros(len(coords), len(coords))
        distance_matrix_update = torch.zeros(len(coords), len(coords))
        e_h = torch.zeros(len(coords), 1)
        for i in range(0,len(coords)):
            for j in range(0,len(coords)):
                e_h = demand[j] #* ((eta * p_trans) / (d_UAV + (h_UAV ** 2)))
                distance[i,j] =  numpy.sqrt(pow(coords[i][0] - coords[j][0] ,2)+pow(coords[i][1]-coords[j][1],2)) 
                distance_matrix[i,j] = (i!=j) * ((p_prop * numpy.sqrt(pow(coords[i][0] - coords[j][0] ,2)+pow(coords[i][1]-coords[j][1],2))/v_max) + e_h + (p_prop * numpy.sqrt(pow(coords[j][0] - coords[0][0] ,2)+pow(coords[j][1]-coords[0][1],2))/v_max))
                distance_matrix_update[i,j] = (i!=j) * ((p_prop * numpy.sqrt(pow(coords[i][0] - coords[j][0] ,2)+pow(coords[i][1]-coords[j][1],2))/v_max) + e_h) 
        while(mask.all() != True): 
                continu = True
                while(continu):
                    if (prev == 0): 
                        selected = torch.argmin(distance_matrix[prev, 1:]) +1
                        #print('selected case 0',selected,mask[selected],distance_matrix[prev, 1:],mask.all())
                    elif (prev == len(coords)-1): 
                        #print('prev =20',torch.argmin(distance_matrix[prev, 1:prev])+1, mask[5], distance_matrix[prev,:],'\n',distance_matrix[:,selected])
                        selected = torch.argmin(distance_matrix[prev, 1:prev-1]) +1
                    elif (prev == 1 or prev == 2): 
                        selected = torch.argmin(distance_matrix[prev, prev+1:])+prev+1
                    else: 
                        if(distance_matrix[prev,torch.argmin(distance_matrix[prev, 1:prev])+1] < distance_matrix[prev,torch.argmin(distance_matrix[prev, prev+1:])+prev+1] ):
                            selected = torch.argmin(distance_matrix[prev, 1:prev])+1
                        else:
                            selected = torch.argmin(distance_matrix[prev, prev+1:]) + prev+1
                    if(mask[selected] == False and selected != prev):
                        continu= False
                
                #print('s:',distance_matrix_update[selected,prev],used_capacity)
                d = distance_matrix_update[prev,selected] + p_prop * distance[selected,0]/v_max
                if(d) > (capacity-used_capacity) or used_capacity > capacity:
                    if(distance_matrix_update[prev,0]> (capacity-used_capacity)):
                        print('FAILURE')
                        break
                    used_capacity = 0
                    lengths += distance[prev,0]
                    selected = 0
                    tour.append(0)
                    
                else:
                    used_capacity += distance_matrix_update[prev, selected]
                    lengths += distance[prev,selected]
                    tour.append(selected)
                    #distance_matrix[prev,:] = 20000
                    distance_matrix[:,prev] = 20000
                    prev = selected
                    mask[selected] = True
                #print('out',selected)
        lengths+= distance[selected,0]    
        sum += lengths
        print('Tour :',tour[:])
        print('Cout:',lengths)
        print('l energie',energie_tour(tour=tour,matrix= distance_matrix_update))
    
   print('average cost:', sum/20)
   
def energie_tour(tour,matrix):
    energie = 0
    for i in range(0,len(tour)-1):
        energie += matrix[tour[i],tour[i+1]]
    energie += matrix[0,tour[0]] + matrix[0,tour[-1]]
    return energie

   
if __name__ == '__main__':
    run()