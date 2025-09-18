import cv2
from src.preprocessing import morph
import numpy as np

MIN_TEXT_AREA = 40
MERGE_GAP = 10
DEBUG=False

def to_grayscale(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def adaptive_bin(gray, block_size=25):
    blur = cv2.GaussianBlur(gray, (5,5),0)
    return cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY,block_size,10)

def find_candidate_rects(img):
    gray = to_grayscale(img)
    bin_img = adaptive_bin(gray)
    inv = 255 - bin_img
    hor_k = max(3, img.shape[1]//100)
    vert_k = 3
    horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (hor_k,1))
    vert = cv2.getStructuringElement(cv2.MORPH_RECT,(1,vert_k))
    connected = cv2.morphologyEx(inv, cv2.MORPH_CLOSE, horiz)
    connected = cv2.morphologyEx(connected, cv2.MORPH_CLOSE, vert)
    contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        if w*h < MIN_TEXT_AREA:
            continue
        if w<10 or h<10:
            continue
        boxes.append((x,y,w,h))
    return boxes

def merge_boxes(boxes, gap=MERGE_GAP):
    if not boxes: return []
    boxes=[list(b) for b in boxes]
    changed=True
    while changed:
        changed=False
        out=[]
        used=[False]*len(boxes)
        for i,a in enumerate(boxes):
            if used[i]: continue
            ax,ay,aw,ah = a
            merged=[ax,ay,ax+aw,ay+ah]
            for j,b in enumerate(boxes):
                if i==j or used[j]: continue
                bx,by,bw,bh=b
                if not (merged[2]+gap<bx or merged[0]-gap>bx+bw or merged[3]+gap<by or merged[1]-gap>by+bh):
                    merged[0]=min(merged[0],bx)
                    merged[1]=min(merged[1],by)
                    merged[2]=max(merged[2],bx+bw)
                    merged[3]=max(merged[3],by+bh)
                    used[j]=True
                    changed=True
            used[i]=True
            out.append((merged[0],merged[1],merged[2]-merged[0],merged[3]-merged[1]))
        boxes=out
    return boxes

def segment_image(img):
    boxes=find_candidate_rects(img)
    boxes=merge_boxes(boxes, gap=MERGE_GAP)
    if DEBUG:
        vis = img.copy()
        for x,y,w,h in boxes:
            cv2.rectangle(vis,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.imshow("Segments",vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return boxes
