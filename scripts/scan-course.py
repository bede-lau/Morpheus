"""Write a known-scale Gaussian SPLAT test room with two alternating divider walls."""
from pathlib import Path
import math
import struct


def course(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("wb") as stream:
        def splat(x,y,z,rgb):
            stream.write(struct.pack("<6f8B",x,y,z,.028,.028,.028,*rgb,245,255,128,128,128))
        for i in range(161):
            for j in range(101):
                splat(i/25,j/25,0,(182,167,146))
        for i in range(101):
            for z in range(1,31):
                y=i/25
                if y<=2.3:
                    splat(1.85,y,z/25,(79,123,112))
                if y>=1.7:
                    splat(4.55,y,z/25,(93,118,139))
    # Same geometry in binary Gaussian PLY and uncompressed KSPLAT v0.1.
    records=list(struct.iter_unpack("<6f8B",path.read_bytes()))
    fields="x y z f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3"
    with path.with_suffix(".ply").open("wb") as stream:
        props="".join(f"property float {key}\n" for key in fields.split())
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(records)}\n{props}end_header\n".encode())
        for x,y,z,s,_,_,r,g,b,*rest in records:
            rgb=[(c/255-.5)/.28209479 for c in (r,g,b)]
            stream.write(struct.pack("<14f",x,y,z,*rgb,math.log(24.5),*([math.log(s)]*3),1,0,0,0))
    with path.with_suffix(".ksplat").open("wb") as stream:
        n=len(records)
        header=bytearray(5120)
        struct.pack_into("<BBxx4I",header,0,0,1,1,1,n,n)
        struct.pack_into("<II",header,4096,n,n)
        stream.write(header)
        for x,y,z,s,_,_,r,g,b,*rest in records:
            stream.write(struct.pack("<10f4B",x,y,z,s,s,s,1,0,0,0,r,g,b,245))
    print(path.parent)


if __name__=="__main__":
    course(Path(".morpheus/training/scans/slalom.splat"))
