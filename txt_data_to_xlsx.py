
import numpy as np 
CAPACITIES = {
        8:20,  
        12:20,
        16:20,
        20:20.,
        24:20,
        28:20,
        50:20,
        100: 20.
    }

def run():
    file_dir = '../data_txt/'
    j = 8
    liste = []
    output = []
    output_inter = []
    for i in range(1,2):
        #output_inter = []
        filename = file_dir+'s_'+str(j)+'_'+str(i)+'.txt'
        f = open(filename,'r')
        lines = f.readlines()
        for line in lines:
            data = line.strip().split(',')
            new_data = [float(x)/3000 for x in data]  
            liste.append(new_data)
            print(liste)
            print('--\n')

        #output_inter.append(liste)
        #output_inter.append(np.zeros((j), dtype=int).tolist())
        #output_inter.append([20])
        output = list(zip(liste, np.zeros((j), dtype=int).tolist(), [20] ))

    print(output)


if __name__ == '__main__':
    run()