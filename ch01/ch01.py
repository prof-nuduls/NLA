import unittest
import numpy as np


"""
Derick Miller
February 1, 2026


PROBLEM 1.1
Given  B is a 4x4 matrix, apply the following transformations

1. Double column 1
2. Halve row 3
3. add Row 3 to row 1
4. interchange col 1 and col 4
5. subtract row 2 from all the other rows
6. replace col 4 by col 3
7. delete column 1 so that B becomes a 4x3 matrix

a. as a product of 8 matrices
b. as a product of ABC

Learnings: Row operations can be represented as left multiplication by an elementary matrix.
           Column operations can be represented as right multiplication by an elementary matrix.



"""
class TestP1(unittest.TestCase):

    def __init__(self,*args, **kwargs):
        super().__init__(*args, **kwargs)
        self.B = [[ 1, 2, 3, 4],
                  [ 5, 6, 7, 8],
                  [ 9,10,11,12],
                  [13,14,15,16]]
        self.B1_ans = [[ 2, 2, 3, 4],
                [10, 6, 7, 8],
                [18,10,11,12],
                [26,14,15,16]]
        self.B2_ans = [[1, 2, 3, 4],
                       [5, 6, 7, 8],
                       [4.5, 5, 5.5, 6],
                       [13,14,15,16]]
        self.B3_ans = [[10,12,14,16],
                       [5,6,7,8],
                       [9,10,11,12],
                       [13,14,15,16]]
        self.B4_ans = [[4,2,3,1],
                  [8,6,7,5],
                  [12,10,11,9],
                  [16,14,15,13]]

        self.B5_ans = [[-4,-4,-4,-4],
                  [5,6,7,8],
                  [4,4,4,4],
                  [8,8,8,8]]
        self.B6_ans = [[1,2,3,3],
                  [5,6,7,7],
                  [9,10,11,11],
                  [13,14,15,15]]
        self.B7_ans = [[2,3,4],
                  [6,7,8],
                  [10,11,12],
                  [14,15,16]]
        
        
    def test_P1_1_1(self):

        self.B1 = [[ 2, 0, 0, 0 ],
            [ 0, 1, 0, 0 ],
            [ 0, 0, 1, 0 ],
            [ 0, 0, 0, 1 ]]
    
        result = np.matmul(self.B,self.B1).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B1_ans)
    def test_P1_1_2(self):
        
        self.B2 = [[1,0,0,0],
              [0,1,0,0],
              [0,0,0.5,0],
              [0,0,0,1]]
    
        result = np.matmul(self.B2,self.B).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B2_ans)
    def test_P1_1_3(self):
        self.B3 = [[1,0,1,0],
              [0,1,0,0],
              [0,0,1,0],
              [0,0,0,1]]
        result = np.matmul(self.B3,self.B).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B3_ans)
    
    def test_P1_1_4(self):
        self.B4 = [[0,0,0,1],
              [0,1,0,0],
              [0,0,1,0],
              [1,0,0,0]]
        result = np.matmul(self.B,self.B4).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B4_ans)
    
    def test_P1_1_5(self):
        self.B5 = [[1,-1,0,0],
              [0,1,0,0],
              [0,-1,1,0],
              [0,-1,0,1]]
        result = np.matmul(self.B5,self.B).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B5_ans)

    def test_P1_1_6(self):
        self.B6 = [[1,0,0,0],
              [0,1,0,0],
              [0,0,1,1],
              [0,0,0,0]]
        result = np.matmul(self.B,self.B6).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B6_ans)
    
    def test_P1_1_7(self):
        self.B7 = [[0,0,0],
              [1,0,0],
              [0,1,0],
              [0,0,1,]]
        result = np.matmul(self.B,self.B7).tolist()
        print(f"\nResult:\n{np.array(result)}")
        self.assertEqual(result, self.B7_ans)
    

    
if __name__ == "__main__":
    unittest.main()



    
    