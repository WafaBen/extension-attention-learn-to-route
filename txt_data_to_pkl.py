
import numpy as np 
import itertools
from utils.data_utils import save_dataset
from itertools import combinations

def run():
    j = 40
    file_dir = '../snsim200new/'
    liste = []
    output = []

    depots_pos = [[1000/3000,500/3000],[2000/3000, 500/3000],[1000/3000,1500/3000],[2000/3000,1500/3000],[1000/3000,2500/3000],[2000/3000,2500/3000]]
    comb = combinations(depots_pos, 3)

    h = 0

    for k in list(comb):
        output = []
        for i in range(1,200):
            filename = file_dir+'s_'+str(j)+'_'+str(i)+'.txt'
            f = open(filename,'r')
            lines = f.readlines()
            liste = []
            for line in lines:
                data = line.strip().split(',')
                new_data = [float(x)/3000 for x in data]  
                liste.append(new_data)

            output.append((list(itertools.chain(k)),liste, np.full(j, 0.0048).tolist(), 20)) #infra, 

        print(output[0])
        save_dataset(output, 'newdata/dataset_'+str(j)+'_capteurs_'+str(h)+'.pkl')
        h += 1
    


if __name__ == '__main__':
    run()

   