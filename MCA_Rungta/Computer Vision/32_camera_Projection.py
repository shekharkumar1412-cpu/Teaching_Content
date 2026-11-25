import numpy as np, cv2

# camera intrinsic matrix
K = np.array([[800, 0, 320],
              [0, 800, 240],
              [0,   0,   1]], dtype=float)


# Finding the pixel cordinates 
# [R|t]Xw = RXw + t 
def project(Xw, R, t, K):
    Xc = (R @ Xw.T).T + t                 # world -> camera
    x  = (K @ Xc.T).T                     # camera -> homogeneous pixels
    return x[:, :2] / x[:, 2:3]           # perspective divide by depth

Xw = np.array([[1, 0.5, 4.0],
               [2, 1.0, 4.0]])

# pure translation t = (0, 0, 1)
print(project(Xw[:1], np.eye(3), np.array([0, 0, 1.0]), K))    

# 90 degree rotation about Z
Rz, _ = cv2.Rodrigues(np.array([0, 0, np.pi / 2]))
print(project(Xw[1:], Rz, np.zeros(3), K).round(1))          
