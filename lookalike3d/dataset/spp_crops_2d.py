'''
ScanNet++ object pairs dataset (3DTwins annotations) with multi-view 2D object crops.

Expected inputs (see docs for the full directory layout):
  anno_dir/<scene_id>.json          pair annotations (templates, similar_pairs, different_pairs)
  crops_dir/<img_crops_subdir>/<scene_id>/<image_name>_<obj_id>.<img_ext>   object crops
  viz_cache_dir/<scene_id>.json     per-image object visibility (used to rank views)
  pairs_dataset_cache               optional JSON list of pairs (skips building pairs from anno_dir)
'''
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
import os
from pathlib import Path
import random

from pymage_size import get_image_size
import torch
from tqdm import tqdm

from lookalike3d.dataset.base import BasePairsDataset, load_crop
from lookalike3d.utils.io import load_json, read_txt_list
from lookalike3d.utils.transforms import Compose
from lookalike3d.utils.visibility import get_obj_visibility, get_top_images_from_visibility


class SPPCrops2DPairsDataset(BasePairsDataset):
    '''
    Pairs of ScanNet++ objects, each represented by 1 or num_views image crops.
    '''
    def __init__(self, scene_list_file, anno_dir, crops_dir,
                 pairs_dataset_cache=None,
                 subset=None, subset_type='first',
                 subset_num_scenes=None,
                 viz_cache_dir=None,
                 use_top_view=True,
                 use_fixed_view=False,
                 use_random_view=False,
                 use_all_topk_images=None,
                 use_random_topk_view_during_training=None,
                 num_views=1,
                 image_size=(224, 224),
                 pad_img_square=True,
                 img_crops_subdir='img_crops',
                 img_ext='jpg',
                 img_transforms=None,
                 min_crop_size=None,
                 min_obj_visibility=None,
                 filter_types=None,
                 ignore_types=None,
                 map_types=None,
                 map_similarity_types=None,
                 use_cached_image_paths=False,
                 add_extra_pairs=False,
                 data_dir=None,
                 ):
        '''
        scene_list_file: txt file with one scene id per line
        anno_dir: dir with <scene_id>.json annotation files
        crops_dir: root dir of the object crops
        pairs_dataset_cache: JSON list of pairs; if None, pairs are created from anno_dir
        subset / subset_type: keep only `subset` pairs (first / random / spaced)
        subset_num_scenes: keep only the first N scenes of the scene list
        viz_cache_dir: dir with <scene_id>.json visibility caches (required for use_top_view)
        use_top_view: pick the views with the highest object visibility
        use_fixed_view / use_random_view: alternatives to use_top_view (single view only)
        use_all_topk_images: single view, create one sample for every pair of the top-k views
        use_random_topk_view_during_training: single view, sample a random view from the top-k views
        num_views: number of views per object (>1 = multi-view input, top views, padded by repetition)
        image_size: pad to square (with white if pad_img_square) and resize to this size
        img_transforms: list of (instantiated) image transforms applied before padding/resizing
        min_crop_size: drop pairs whose (first) crops are smaller than this (pixels)
        min_obj_visibility: drop pairs whose (first) crops have lower object visibility
        filter_types / ignore_types: keep / drop these GT types
        map_types: {type: new_type} GT remapping
        map_similarity_types: {similarity_type: new_type}, remap GT based on gt_similarity_types
        use_cached_image_paths: use image paths stored in the cache instead of picking views
        add_extra_pairs: add extra identical/different pairs for objects that only appear in one
            kind of pair (requires data_dir = ScanNet++ data dir and the scannetpp toolkit)
        '''
        super().__init__(subset=subset, subset_type=subset_type)

        self.anno_dir = Path(anno_dir)
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.scene_list_file = scene_list_file
        self.pairs_dataset_cache = pairs_dataset_cache
        self.crops_dir = Path(crops_dir)
        self.viz_cache_dir = viz_cache_dir
        self.image_size = image_size
        self.img_crops_subdir = img_crops_subdir
        self.min_crop_size = min_crop_size
        self.min_obj_visibility = min_obj_visibility
        self.filter_types = filter_types
        self.ignore_types = ignore_types
        self.map_types = map_types
        self.map_similarity_types = map_similarity_types
        self.img_ext = img_ext
        self.pad_img_square = pad_img_square
        self.num_views = num_views

        self.use_fixed_view = use_fixed_view
        self.use_top_view = use_top_view
        self.use_random_view = use_random_view
        self.add_extra_pairs = add_extra_pairs
        self.use_all_topk_images = use_all_topk_images
        self.use_cached_image_paths = use_cached_image_paths
        self.use_random_topk_view_during_training = use_random_topk_view_during_training
        self.requires_visibility_data = self.use_top_view or self.use_random_topk_view_during_training

        # scene list, keep only scenes with annotations
        self.scene_list = None
        if scene_list_file is not None:
            self.scene_list = read_txt_list(scene_list_file)
            print(f'Scenes in list: {len(self.scene_list)}')
            self.scene_list = [scene for scene in self.scene_list if (self.anno_dir / f'{scene}.json').exists()]
            print(f'Scenes with annotations: {len(self.scene_list)}')
            if subset_num_scenes is not None:
                self.scene_list = self.scene_list[:subset_num_scenes]
                print(f'Keeping only {subset_num_scenes} scenes')

        if self.requires_visibility_data:
            self.load_visibility_data()
            print(f'Loaded visibility data for {len(self.visibility_data)} scenes')
            self.scene_list = [sid for sid in self.scene_list if sid in self.visibility_data]
            print(f'Scene list after filtering by visibility data: {len(self.scene_list)}')

        ##### create pairs / load from cache #####
        if pairs_dataset_cache is not None:
            self.pairs_dataset = load_json(pairs_dataset_cache)
            print(f'Loaded pairs dataset from cache: {len(self.pairs_dataset)}')
        else:
            self.pairs_dataset = self.create_pairs_dataset()
            print(f'Pairs dataset before filtering: {len(self.pairs_dataset)}')
            for sample in self.pairs_dataset:
                sample['obj_key1'] = self.obj1_key(sample)
                sample['obj_key2'] = self.obj2_key(sample)

        ##### pick the views of each object #####
        self.pairs_dataset = self.pick_images(self.pairs_dataset)
        print(f'Dataset with images: {len(self.pairs_dataset)}')

        ##### filtering #####
        if self.min_crop_size is not None:
            self.pairs_dataset = self.filter_by_crop_size(self.pairs_dataset)
            print(f'Dataset after filtering by crop size: {len(self.pairs_dataset)}')

        if self.min_obj_visibility is not None:
            self.pairs_dataset = self.filter_by_object_visibility(self.pairs_dataset)
            print(f'Dataset after filtering by object visibility: {len(self.pairs_dataset)}')

        if self.ignore_types:
            self.pairs_dataset = self.filter_by_ignore_types(self.pairs_dataset)
            print(f'Dataset after filtering by ignore types: {len(self.pairs_dataset)}')

        if self.filter_types:
            self.pairs_dataset = self.filter_by_filter_types(self.pairs_dataset)
            print(f'Dataset after filtering by filter types: {len(self.pairs_dataset)}')

        if self.use_random_topk_view_during_training:
            self.pairs_dataset = self.filter_has_topk_views(self.pairs_dataset)
            print(f'Dataset after filtering has topk views: {len(self.pairs_dataset)}')

        if self.subset:
            self.select_subset_dataset()
            print(f'Dataset after selecting subset: {len(self.pairs_dataset)}')

        self.img_transform = Compose(img_transforms) if img_transforms is not None else None

        if self.map_types:
            self.pairs_dataset = self.map_types_with_mapping(self.pairs_dataset)
            print(f'Mapped types: {self.map_types}')

        if self.map_similarity_types:
            self.pairs_dataset = self.map_by_similarity_types(self.pairs_dataset)
            print(f'Mapped by similarity types: {self.map_similarity_types}')

    ############ object keys ############
    @staticmethod
    def obj1_key(sample):
        return (sample['scene_id1'], sample['obj_id1'])

    @staticmethod
    def obj2_key(sample):
        return (sample['scene_id2'], sample['obj_id2'])

    @staticmethod
    def key_to_obj_id(key):
        return key[1]

    @staticmethod
    def key_to_scene_id(key):
        return key[0]

    ############ pairs from annotations ############
    def create_pairs_dataset(self):
        '''
        identical = all pairs of objects from the same template
        similar / different = the annotated similar_pairs / different_pairs
        '''
        anno_files = [load_json(self.anno_dir / f'{scene}.json') for scene in self.scene_list]
        print(f'Loaded {len(anno_files)} annotation files from {self.anno_dir}')

        pairs_dataset = []
        for scene_id, anno in zip(self.scene_list, anno_files):
            # each object belongs to a template (possibly with a single object) which has the class name
            obj_to_class = {}
            for template in anno['templates']:
                for obj in template['objects']:
                    obj_to_class[obj] = template['class_name']

            for template in anno['templates']:
                for obj1, obj2 in combinations(template['objects'], 2):
                    pairs_dataset.append({
                        'scene_id1': scene_id,
                        'scene_id2': scene_id,
                        'obj_id1': obj1,
                        'obj_id2': obj2,
                        'type': 'identical',
                        'class_name1': template['class_name'],
                        'class_name2': template['class_name'],
                    })

            for pairtype, pairs in [('similar', anno['similar_pairs']), ('different', anno['different_pairs'])]:
                for pair_info in pairs:
                    # similar pairs: dict with 'pair' and 'classification' (similarity types)
                    # different pairs: [obj_id1, obj_id2]
                    if isinstance(pair_info, dict) and 'pair' in pair_info:
                        obj1, obj2 = pair_info['pair']
                    else:
                        obj1, obj2 = pair_info
                    sample = {
                        'scene_id1': scene_id,
                        'scene_id2': scene_id,
                        'obj_id1': obj1,
                        'obj_id2': obj2,
                        # all similarity types are collapsed into "similar"
                        'type': pairtype,
                        'class_name1': obj_to_class[obj1],
                        'class_name2': obj_to_class[obj2],
                    }
                    if 'classification' in pair_info:
                        sample['gt_similarity_types'] = pair_info['classification']
                    pairs_dataset.append(sample)

        print(f'Created pairs from annotations: {len(pairs_dataset)}')
        if self.add_extra_pairs:
            pairs_dataset = self.add_extra_pairs_to_dataset(pairs_dataset)
            print(f'After adding extra pairs: {len(pairs_dataset)}')

        return pairs_dataset

    def _load_scene_objects(self, scene_id):
        # requires the ScanNet++ toolkit: https://github.com/scannetpp/scannetpp
        from scannetpp.common.scene_release import ScannetppScene_Release
        from scannetpp.common.utils.anno import load_annotation
        scene = ScannetppScene_Release(scene_id, self.data_dir)
        return load_annotation(scene.scan_anno_json_path, bboxes_only=True,
                               segments_path=scene.scan_mesh_segs_path,
                               return_vertex_obj_ids=False)['objects']

    def add_extra_pairs_to_dataset(self, pairs_dataset):
        '''
        Add extra pairs so that more objects can be used as triplet anchors:
        - objects only in identical pairs: add a different pair with a random object of another class
        - objects only in similar/different pairs: add an identical pair of 2 random views of the object
        '''
        unique_models = set([tuple(self.obj1_key(pair)) for pair in pairs_dataset]).union(
            set([tuple(self.obj2_key(pair)) for pair in pairs_dataset]))
        identical_ndxs = [i for i in range(len(pairs_dataset)) if pairs_dataset[i]['type'] == 'identical']
        similar_ndxs = [i for i in range(len(pairs_dataset)) if pairs_dataset[i]['type'] == 'similar']
        different_ndxs = [i for i in range(len(pairs_dataset)) if pairs_dataset[i]['type'] == 'different']

        def has_model(i, model):
            return tuple(self.obj1_key(pairs_dataset[i])) == model or tuple(self.obj2_key(pairs_dataset[i])) == model

        only_in_identical, only_in_simdiff = [], []
        for model in unique_models:
            has_identical = any(has_model(i, model) for i in identical_ndxs)
            has_similar = any(has_model(i, model) for i in similar_ndxs)
            has_different = any(has_model(i, model) for i in different_ndxs)
            if has_identical and not has_similar and not has_different:
                only_in_identical.append(model)
            if (has_similar or has_different) and not has_identical:
                only_in_simdiff.append(model)

        extra_identical, extra_different = [], []
        scene_annos = {}

        for model in tqdm(only_in_identical, desc='pick_different_pairs'):
            obj_id, scene_id = self.key_to_obj_id(model), self.key_to_scene_id(model)
            if scene_id not in scene_annos:
                scene_annos[scene_id] = self._load_scene_objects(scene_id)
            anno_objects = scene_annos[scene_id]

            class_name = anno_objects[obj_id]['label']
            all_class_names = [anno_objects[oid]['label'] for oid in anno_objects.keys()]
            other_class_names = [name for name in all_class_names if name != class_name]
            if len(other_class_names) == 0:
                continue
            other_class = random.choice(other_class_names)
            other_class_obj_ids = [oid for oid, anno in anno_objects.items() if anno['label'] == other_class]
            other_class_obj_id = random.choice(other_class_obj_ids)
            extra_different.append({
                'scene_id1': scene_id,
                'scene_id2': scene_id,
                'obj_id1': obj_id,
                'obj_id2': other_class_obj_id,
                'type': 'different',
                'class_name1': class_name,
                'class_name2': other_class,
            })

        # scene id -> obj id -> crop image names
        scene_crop_images = {}

        for model in tqdm(only_in_simdiff, desc='pick_identical_pairs'):
            obj_id, scene_id = self.key_to_obj_id(model), self.key_to_scene_id(model)
            if scene_id not in scene_annos:
                scene_annos[scene_id] = self._load_scene_objects(scene_id)
            class_name = scene_annos[scene_id][obj_id]['label']

            if scene_id not in scene_crop_images:
                crops_dir = self.crops_dir / self.img_crops_subdir / scene_id
                crop_image_names = [Path(img_name) for img_name in os.listdir(crops_dir)]
                crop_image_obj_ids = [int(img_name.stem.split('_')[-1]) for img_name in crop_image_names]
                obj_crop_image_names = defaultdict(list)
                for crop_obj_id in set(crop_image_obj_ids):
                    for crop_image_name, crop_image_obj_id in zip(crop_image_names, crop_image_obj_ids):
                        if crop_image_obj_id == crop_obj_id:
                            obj_crop_image_names[crop_obj_id].append(crop_image_name)
                scene_crop_images[scene_id] = obj_crop_image_names

            obj_crop_image_names = scene_crop_images[scene_id]
            if obj_id not in obj_crop_image_names:
                continue
            crop_image_names = obj_crop_image_names[obj_id]
            if len(crop_image_names) < 2:
                continue
            crop_image_pair = random.choice(list(combinations(crop_image_names, 2)))
            extra_identical.append({
                'scene_id1': scene_id,
                'scene_id2': scene_id,
                'obj_id1': obj_id,
                'obj_id2': obj_id,
                'type': 'identical',
                'class_name1': class_name,
                'class_name2': class_name,
                'img1_filename': str(crop_image_pair[0]),
                'img2_filename': str(crop_image_pair[1]),
                'img1_filepath': str(self.get_crop_full_path(scene_id, crop_image_pair[0])),
                'img2_filepath': str(self.get_crop_full_path(scene_id, crop_image_pair[1])),
            })

        pairs_dataset.extend(extra_identical)
        pairs_dataset.extend(extra_different)
        return pairs_dataset

    ############ visibility and crops ############
    def load_visibility_data(self):
        if self.viz_cache_dir is None:
            raise ValueError('viz_cache_dir is required when using top views')
        self.visibility_data = {}
        viz_cache_dir = Path(self.viz_cache_dir)
        for scene_id in self.scene_list:
            viz_cache_path = viz_cache_dir / f'{scene_id}.json'
            if not viz_cache_path.exists():
                print(f'Visibility cache not found for scene {scene_id} at {viz_cache_path}')
                continue
            self.visibility_data[scene_id] = load_json(viz_cache_path)

    def get_crops(self, scene_id, obj_id):
        '''
        all crop files of this object: <image_name>_<obj_id>.<img_ext>
        '''
        crops_dir = self.crops_dir / self.img_crops_subdir / scene_id
        if not crops_dir.exists():
            return []
        return [crops_dir / fname for fname in os.listdir(crops_dir) if fname.endswith(f'_{obj_id}.{self.img_ext}')]

    def get_crop_full_path(self, scene_id, image_name):
        return self.crops_dir / self.img_crops_subdir / scene_id / image_name

    def get_top_crops(self, scene_id, obj_id):
        '''
        crop paths of the object ordered by visibility (top use_all_topk_images)
        '''
        crop_paths = self.get_crops(scene_id, obj_id)
        if len(crop_paths) == 0:
            return None
        top_images = get_top_images_from_visibility(obj_id, self.visibility_data[scene_id])
        top_images = [f'{img}_{obj_id}.{self.img_ext}' for img in top_images]
        crop_names = [p.name for p in crop_paths]
        top_images = [p for p in top_images if p in crop_names]
        if len(top_images) == 0:
            return []
        top_images = top_images[:self.use_all_topk_images]
        return [self.get_crop_full_path(scene_id, img) for img in top_images]

    @staticmethod
    def _pad_view_list(view_list, num_views):
        '''
        Pad or truncate view list to exactly num_views by repeating the last view.
        '''
        view_list = view_list[:num_views]
        while len(view_list) < num_views:
            view_list.append(view_list[-1])
        return view_list

    @staticmethod
    def _filter_empty_images(crop_paths):
        filtered = []
        for crop_path in crop_paths:
            w, h = get_image_size(str(crop_path)).get_dimensions()
            if w == 0 or h == 0:
                continue
            filtered.append(crop_path)
        return filtered

    def pick_images(self, dataset):
        '''
        Pick the view(s) of both objects for each pair and store their paths in the sample.
        Pairs without crops (or visibility info) are dropped.
        '''
        dataset_with_images = []
        for sample in dataset:
            if self.use_cached_image_paths and all([key in sample for key in ['img1_filename', 'img2_filename', 'img1_filepath', 'img2_filepath']]):
                dataset_with_images.append(sample)
                continue

            scene_id1 = sample['scene_id1']
            scene_id2 = sample['scene_id2']
            if self.scene_list is not None and (scene_id1 not in self.scene_list or scene_id2 not in self.scene_list):
                continue

            obj_id1 = sample['obj_id1']
            obj_id2 = sample['obj_id2']
            crop_paths1 = self.get_crops(scene_id1, obj_id1)
            crop_paths2 = self.get_crops(scene_id2, obj_id2)
            if len(crop_paths1) == 0 or len(crop_paths2) == 0:
                continue

            if self.use_top_view:
                # image names sorted by object visibility
                top_images1, top_visibilities1 = get_top_images_from_visibility(
                    obj_id1, self.visibility_data[scene_id1], return_visiblities=True)
                top_images2, top_visibilities2 = get_top_images_from_visibility(
                    obj_id2, self.visibility_data[scene_id2], return_visiblities=True)
                # crop filename format: <image_name>_<obj_id>.<ext>
                top_images1 = [f'{img}_{obj_id1}.{self.img_ext}' for img in top_images1]
                top_images2 = [f'{img}_{obj_id2}.{self.img_ext}' for img in top_images2]

                # keep the top images for which crops exist
                crop_names1 = [p.name for p in crop_paths1]
                crop_names2 = [p.name for p in crop_paths2]
                top_images1 = [p for p in top_images1 if p in crop_names1]
                top_images2 = [p for p in top_images2 if p in crop_names2]
                top_visibilities1 = [v for (v, p) in zip(top_visibilities1, top_images1) if p in crop_names1]
                top_visibilities2 = [v for (v, p) in zip(top_visibilities2, top_images2) if p in crop_names2]

                if len(top_images1) == 0 or len(top_images2) == 0:
                    continue

                if self.num_views > 1:
                    # multi-view: top num_views views, skipping empty images
                    crop1 = [self.get_crop_full_path(scene_id1, img) for img in top_images1[:self.num_views]]
                    crop2 = [self.get_crop_full_path(scene_id2, img) for img in top_images2[:self.num_views]]
                    crop1 = self._filter_empty_images(crop1)
                    crop2 = self._filter_empty_images(crop2)
                elif self.use_all_topk_images:
                    # all pairs of the top-k views of both objects
                    crop1 = [self.get_crop_full_path(scene_id1, img) for img in top_images1[:self.use_all_topk_images]]
                    crop2 = [self.get_crop_full_path(scene_id2, img) for img in top_images2[:self.use_all_topk_images]]
                else:
                    # the single view with the highest visibility
                    crop1 = self.get_crop_full_path(scene_id1, top_images1[0])
                    crop2 = self.get_crop_full_path(scene_id2, top_images2[0])
                    sample['visibility1'] = top_visibilities1[0]
                    sample['visibility2'] = top_visibilities2[0]
            elif self.use_fixed_view:
                crop1 = crop_paths1[0]
                crop2 = crop_paths2[0]
            elif self.use_random_view:
                crop1 = random.choice(crop_paths1)
                crop2 = random.choice(crop_paths2)
            else:
                raise ValueError('No view selection method specified')

            if self.num_views > 1:
                if not isinstance(crop1, list):
                    crop1 = [crop1]
                if not isinstance(crop2, list):
                    crop2 = [crop2]
                crop1 = self._pad_view_list(crop1, self.num_views)
                crop2 = self._pad_view_list(crop2, self.num_views)

                sample['imgs1_filepaths'] = [str(p) for p in crop1]
                sample['imgs1_filenames'] = [Path(p).name for p in crop1]
                sample['imgs2_filepaths'] = [str(p) for p in crop2]
                sample['imgs2_filenames'] = [Path(p).name for p in crop2]
                # single-view keys = first (best) view
                sample['img1_filepath'] = sample['imgs1_filepaths'][0]
                sample['img1_filename'] = sample['imgs1_filenames'][0]
                sample['img2_filepath'] = sample['imgs2_filepaths'][0]
                sample['img2_filename'] = sample['imgs2_filenames'][0]
                dataset_with_images.append(sample)
            elif isinstance(crop1, list) and isinstance(crop2, list):
                # one sample for each pair of views
                for crop1_img in crop1:
                    for crop2_img in crop2:
                        tmp_sample = deepcopy(sample)
                        tmp_sample['img1_filepath'] = str(crop1_img)
                        tmp_sample['img1_filename'] = crop1_img.name
                        tmp_sample['img2_filepath'] = str(crop2_img)
                        tmp_sample['img2_filename'] = crop2_img.name
                        dataset_with_images.append(tmp_sample)
            else:
                sample['img1_filepath'] = str(crop1)
                sample['img1_filename'] = crop1.name
                sample['img2_filepath'] = str(crop2)
                sample['img2_filename'] = crop2.name
                dataset_with_images.append(sample)
        return dataset_with_images

    ############ filters ############
    def filter_has_topk_views(self, dataset):
        '''
        Keep only samples where both objects have top-k views
        '''
        selected_dataset = []
        for sample in dataset:
            scene_id1, obj_id1 = sample['obj_key1']
            scene_id2, obj_id2 = sample['obj_key2']
            if self.scene_list is not None and (scene_id1 not in self.scene_list or scene_id2 not in self.scene_list):
                continue
            crop_paths1 = self.get_top_crops(scene_id1, obj_id1)
            crop_paths2 = self.get_top_crops(scene_id2, obj_id2)
            if not crop_paths1 or not crop_paths2:
                continue
            selected_dataset.append(sample)
        return selected_dataset

    def filter_by_object_visibility(self, dataset):
        '''
        drop samples whose (first) crops have object visibility < min_obj_visibility
        '''
        filtered_dataset = []
        for sample in tqdm(dataset, desc='Filtering by object visibility'):
            # <image_name>_<obj_id>.<ext> -> <image_name>
            img1_img_name = '_'.join(str(sample['img1_filename']).split('_')[:-1])
            img2_img_name = '_'.join(str(sample['img2_filename']).split('_')[:-1])
            visibility1 = get_obj_visibility(sample['obj_id1'], img1_img_name, self.visibility_data[sample['scene_id1']])
            visibility2 = get_obj_visibility(sample['obj_id2'], img2_img_name, self.visibility_data[sample['scene_id2']])
            if min(visibility1, visibility2) < self.min_obj_visibility:
                continue
            filtered_dataset.append(sample)
        return filtered_dataset

    def filter_by_crop_size(self, dataset):
        '''
        drop samples where h or w of the (first) crops is less than min_crop_size
        '''
        filtered_dataset = []
        for sample in tqdm(dataset, desc='Filtering by crop size'):
            w1, h1 = get_image_size(str(sample['img1_filepath'])).get_dimensions()
            w2, h2 = get_image_size(str(sample['img2_filepath'])).get_dimensions()
            if min(w1, h1, w2, h2) < self.min_crop_size:
                continue
            filtered_dataset.append(sample)
        return filtered_dataset

    def map_by_similarity_types(self, dataset):
        '''
        Remap the GT type based on gt_similarity_types, e.g. {"same_color": "identical"}.
        If multiple keys match, the last one wins.
        '''
        mapped_count = 0
        for sample in dataset:
            gt_sim_types = sample.get('gt_similarity_types', [])
            if not gt_sim_types:
                continue
            for sim_type, new_gt_type in self.map_similarity_types.items():
                if sim_type in gt_sim_types and sample['type'] != new_gt_type:
                    sample['type'] = new_gt_type
                    mapped_count += 1
        print(f'  Remapped {mapped_count} samples by similarity type')
        return dataset

    ############ loading ############
    def _load_and_preprocess_img(self, img_path):
        return load_crop(img_path, self.image_size, self.pad_img_square, self.img_transform)

    def __getitem__(self, idx):
        sample = deepcopy(self.pairs_dataset[idx])
        sample['idx'] = idx

        if self.num_views > 1 and 'imgs1_filepaths' in sample:
            # multi-view: (K, C, H, W) for each object
            imgs1 = torch.stack([self._load_and_preprocess_img(p) for p in sample['imgs1_filepaths']], dim=0)
            imgs2 = torch.stack([self._load_and_preprocess_img(p) for p in sample['imgs2_filepaths']], dim=0)
            sample['imgs1'] = imgs1
            sample['imgs2'] = imgs2
            sample['img1'] = imgs1[0]
            sample['img2'] = imgs2[0]
        elif self.use_random_topk_view_during_training:
            # random view from the top-k views of each object
            scene_id1, obj_id1 = sample['obj_key1']
            scene_id2, obj_id2 = sample['obj_key2']
            topk_views1 = self.get_top_crops(scene_id1, obj_id1)[:self.use_random_topk_view_during_training]
            topk_views2 = self.get_top_crops(scene_id2, obj_id2)[:self.use_random_topk_view_during_training]
            sample['img1'] = self._load_and_preprocess_img(random.choice(topk_views1))
            sample['img2'] = self._load_and_preprocess_img(random.choice(topk_views2))
        else:
            sample['img1'] = self._load_and_preprocess_img(sample['img1_filepath'])
            sample['img2'] = self._load_and_preprocess_img(sample['img2_filepath'])

        return sample
