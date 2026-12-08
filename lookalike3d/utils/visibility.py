'''
Helpers for the per-scene visibility caches (<viz_cache_dir>/<scene_id>.json):
{"images": {"<image_name>": {"objects": {"<obj_id>": {"visible_vertices_frac": float}}}}}
'''


def get_obj_visibility(obj_id, img_name, visibility_data):
    '''
    visibility of an object in an image (fraction of visible mesh vertices)
    '''
    return visibility_data['images'][img_name]['objects'][str(obj_id)]['visible_vertices_frac']


def get_top_images_from_visibility(obj_id, visibility_data, return_visiblities=False):
    '''
    obj_id: object id
    visibility_data: visibility data for a scene
    return: list of image names sorted from max to min visible vertices fraction
    '''
    images_visibilites = []
    for i_name in visibility_data['images']:
        objects = visibility_data['images'][i_name]['objects']
        if str(obj_id) in objects and 'visible_vertices_frac' in objects[str(obj_id)]:
            images_visibilites.append((i_name, objects[str(obj_id)]['visible_vertices_frac']))
    images_visibilites.sort(key=lambda x: x[1], reverse=True)
    top_images = [i_name for i_name, _ in images_visibilites]
    top_visibilities = [visibility for _, visibility in images_visibilites]

    if return_visiblities:
        return top_images, top_visibilities
    return top_images
