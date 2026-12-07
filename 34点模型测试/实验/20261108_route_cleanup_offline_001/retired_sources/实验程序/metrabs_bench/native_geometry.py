"""Fixed single-person, zero-distortion geometry for the locked GPA protocol.

Adapted from the author's multiperson_model.py, warping.py and tfu3d.py.
The conversion gate compares this path with the original SavedModel API.
"""
from __future__ import annotations


def create_cropper(tf, resolution):
    @tf.function(input_signature=[tf.TensorSpec([256,256,3],tf.uint8),
                                 tf.TensorSpec([4],tf.float32),tf.TensorSpec([3,3],tf.float32)])
    def crop(image,box,intrinsic):
        x,y,w,h=tf.unstack(box)
        points=tf.stack([[x+w/2,y+h/2,1.],[x+w/2,y,1.],[x+w,y+h/2,1.],
                         [x+w/2,y+h,1.],[x,y+h/2,1.]])
        rays=points@tf.transpose(tf.linalg.inv(intrinsic))
        forward=rays[0]/tf.linalg.norm(rays[0])
        right=tf.linalg.cross(forward,tf.constant([0.,-1.,0.]))
        right=tf.where(tf.linalg.norm(right)==0,tf.stack([forward[2],0.,-forward[0]]),right)
        right=right/tf.linalg.norm(right)
        down=tf.linalg.cross(forward,right)
        rotation=tf.stack([right,down,forward])
        sides=rays[1:]@tf.transpose(intrinsic@rotation)
        sides=sides[:,:2]/sides[:,2:]
        extent=tf.maximum(tf.linalg.norm(sides[0]-sides[2]),tf.linalg.norm(sides[1]-sides[3]))
        scale=tf.cast(resolution,tf.float32)/extent*tf.constant(1.05)
        k=tf.concat([tf.concat([intrinsic[:2,:2]*scale,tf.fill([2,1],tf.cast(resolution,tf.float32)/2)],axis=1),
                     tf.constant([[0.,0.,1.]])],axis=0)
        level=tf.cast(tf.clip_by_value(tf.floor(-tf.math.log(scale)/tf.math.log(2.)),0.,2.),tf.int32)
        decoded=(tf.cast(image,tf.float32)/255.)**2.2
        half=tf.nn.avg_pool2d(decoded[None],2,2,'VALID')[0]
        quarter=tf.nn.avg_pool2d(half[None],2,2,'VALID')[0]
        source=tf.switch_case(level,[lambda:decoded,lambda:half,lambda:quarter])
        factor=1./tf.pow(2.,tf.cast(level,tf.float32));shift=(factor-1.)/2
        level_matrix=tf.stack([[factor,0.,shift],[0.,factor,shift],[0.,0.,1.]])
        homography=level_matrix@intrinsic@tf.linalg.inv(k@rotation)
        transform=tf.reshape(homography,[-1])[:8]/homography[2,2]
        warped=tf.raw_ops.ImageProjectiveTransformV3(images=source[None],transforms=transform[None],
                    output_shape=tf.constant([resolution,resolution]),interpolation='BILINEAR',
                    fill_mode='CONSTANT',fill_value=tf.constant(0.))
        return tf.cast(warped**(tf.constant(.8)/2.2),tf.float16),k[None],rotation
    return crop
