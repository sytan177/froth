import copy, threading, time, torch, pickle, os, h5py
from math import ceil
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed, effective_n_jobs
from typing import Union, Optional, Dict, Any
from scipy.interpolate import RegularGridInterpolator
from sklearn.preprocessing import RobustScaler
from scipy.ndimage import rotate, binary_fill_holes

from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import to_undirected, add_self_loops, remove_self_loops
from torch_geometric.loader import NeighborLoader

from .utils import load_masked_snapshot, setup_logging
from .config import ModelConfig, SnapConfig, ImageConfig

import logging
logger = logging.getLogger(__name__)

class ProcessingSnapshot():
    def __init__(self, i_SnapData, config=None):
        self.snap = i_SnapData
        self.config = config or SnapConfig()
    
    def get_Rz_bins(self):
        z_min, z_max = self.snap.pos[:, 2].min(), self.snap.pos[:, 2].max()
        R_min, R_max = self.snap.pos_R.min(), self.snap.pos_R.max()
        # z edges on the z_bin_size grid (multiples of dz), not the data's own
        # min/max -- those shift every edge with whichever cells sit outermost,
        # so the same region got a different vertical profile than the one the
        # model was trained with (edges at -1, -0.95, ..., 1). The 1%-of-a-bin
        # tolerance stops the loader's padding (pad=1e-4 past z_limit) from
        # adding a near-empty extra bin at either end.
        dz = self.config.z_bin_size
        z_lo = np.floor(z_min / dz + 0.01) * dz
        z_hi = np.ceil(z_max / dz - 0.01) * dz
        num_z_bins = int(round((z_hi - z_lo) / dz))
        # same 1%-of-a-bin tolerance for R: the loader's padding (R^2 +- pad)
        # makes an 8-10 kpc ring span a hair over 2 kpc, which ceil() would
        # otherwise turn into 2 bins instead of the 1 the model was trained with
        num_R_bins = max(1, ceil((R_max - R_min) / self.config.R_bin_size - 0.01))

        z_bins = np.linspace(z_lo, z_hi, num_z_bins + 1)
        R_bins = np.linspace(R_min, R_max, num_R_bins + 1)
        return z_bins, R_bins 
    
    def get_vertical_profile(self, quantity):
        z_bins, R_bins = self.get_Rz_bins()            
        z_centers = 0.5 * (z_bins[:-1] + z_bins[1:])
        R_centers = 0.5 * (R_bins[:-1] + R_bins[1:])

        if quantity == 'density':
            data = self.snap.den
        elif quantity == 'temperature':
            data = self.snap.tem
        else:
            raise ValueError(f"Unknown quantity: {quantity}")
            
        path = self.snap._file_config.profile_file(quantity)
        if os.path.exists(path) and not self.config.force_recompute:
            logger.info(f"-----> loading vertical {quantity} profile ...")
            with open(path, 'rb') as f:
                interp_func = pickle.load(f)
        else:
            logger.info(f"-----> creating vertical {quantity} profile ...")
            mass_per_bin, _, _ = np.histogram2d(self.snap.pos_R, self.snap.pos[:, 2],
                                                bins=[R_bins, z_bins], weights=self.snap.mass)
            weights = data * self.snap.mass
            weighted_sum, _, _ = np.histogram2d(self.snap.pos_R, self.snap.pos[:, 2], 
                                                bins=[R_bins, z_bins], weights=weights)
            mean_per_bin = weighted_sum / mass_per_bin
            interp_func = RegularGridInterpolator((R_centers, z_centers), mean_per_bin, method='nearest', bounds_error=False, fill_value=None)
            if self.config.save_scaler:
                logger.info(f"-----> saving vertical {quantity} profile ...")
                with open(path, 'wb') as f:
                    pickle.dump(interp_func, f)
                logger.info(f"   ✔   saved to {path}.")
        return data, interp_func

    def get_vertical_density_profile(self):
        z_bins, R_bins = self.get_Rz_bins()            
        z_centers = 0.5 * (z_bins[:-1] + z_bins[1:])
        R_centers = 0.5 * (R_bins[:-1] + R_bins[1:])

        path = self.snap._file_config.profile_file('density')
        if os.path.exists(path) and not self.config.force_recompute:
            logger.info(f"-----> loading vertical density profile ...")
            with open(path, 'rb') as f:
                interp_func = pickle.load(f)
        else:
            logger.info(f"-----> creating vertical density profile ...")
            mass_per_bin, _, _ = np.histogram2d(self.snap.pos_R, self.snap.pos[:, 2],
                                                bins=[R_bins, z_bins], weights=self.snap.mass)
            volume_per_bin, _, _ = np.histogram2d(self.snap.pos_R, self.snap.pos[:, 2],
                                                bins=[R_bins, z_bins], weights=self.snap.mass / self.snap.den)
            mean_per_bin = mass_per_bin / volume_per_bin
            interp_func = RegularGridInterpolator((R_centers, z_centers), mean_per_bin, method='linear',
                                                  bounds_error=False, fill_value=None)
            if self.config.save_scaler:
                logger.info(f"-----> saving vertical density profile ...")
                with open(path, 'wb') as f:
                    pickle.dump(interp_func, f)
                logger.info(f"   ✔   saved to {path}.")
        return self.snap.den, interp_func
        
    
    def scale_quantity(self, quantity: str):
        path = self.snap._file_config.scaler_file(quantity)
        if quantity == 'temperature' and not os.path.exists(path):
            logger.warning(
                "Gas temperature scaler not found at '%s'. Installation may be incomplete — "
                "try reinstalling the package.", path)
            return None

        if quantity == 'density' and not os.path.exists(path):
            logger.warning(
                "Gas density scaler not found at '%s'. Installation may be incomplete — "
                "try reinstalling the package.", path)
            return None
            
        if quantity == 'density':
            if self.config.normalize:
                logger.info(f"-----> normalizing density with vertical profile ...")
                data, profile_func = self.get_vertical_density_profile()
                positions = np.c_[self.snap.pos_R, self.snap.pos[:, 2]]
                data = data / profile_func(positions)
            else:
                logger.info(f"-----> skipping density vertical profile normalization, "
                            f"scaling density with reference value at R = 8 kpc, z = 0 kpc ...")
                data = self.snap.den / self.config.reference_density
                
        if quantity == 'temperature':
            data = self.snap.tem            
        
        log_corrected = np.log(data).reshape(-1, 1)

        if os.path.exists(path):
            with open(path, 'rb') as f:
                logger.info(f"-----> loading {quantity} scaler ...")
                scaler = pickle.load(f)
            scaled_data = scaler.transform(log_corrected).flatten()
            logger.info(f"   ✔   {quantity} scaled.")

        '''if os.path.exists(path) and not (self.config.force_recompute and quantity == 'density'):
            with open(path, 'rb') as f:
                logger.info(f"-----> loading {quantity} scaler ...")
                scaler = pickle.load(f)
            scaled_data = scaler.transform(log_corrected).flatten()
            logger.info(f"   ✔   {quantity} scaled.")
        else:
            logger.info(f"-----> creating {quantity} scaler ...")
            scaler = RobustScaler()
            scaled_data = scaler.fit_transform(log_corrected).flatten()
            logger.info(f"   ✔   {quantity} scaled.")
            if self.config.save_scaler:
                logger.info(f"-----> saving vertical {quantity} profile ...")
                with open(path, 'wb') as f:
                    pickle.dump(scaler, f)
                logger.info(f"   ✔   saved to {path}.")'''        
        return scaled_data
    
    def prepare_features(self, feature_names):
        scaled_features = []
        for feature in feature_names:
            scaled_features.append(self.scale_quantity(feature))
        return np.vstack(scaled_features)
    
    @staticmethod
    def prepare_chunk(id_to_index, phy_cons, voronoi_file, pos, distance_threshold):
        vor_data = np.load(voronoi_file)
        gas_ids_chunk = vor_data['gas_ids']
        ridge_points = vor_data['vor_ridge_points']    # local indices into gas_ids_chunk's own order

        # chunk-sized index array, not a snapshot-sized boolean mask (what
        # pd.Series(gas_ids).isin(gas_ids_chunk) used to build) -- with
        # several chunks collected into one list before the reduction loop
        # runs, that meant one full-snapshot-sized mask alive per chunk at
        # once. Also fixes node/edge correspondence: phy_cons must be
        # indexed in gas_ids_chunk's own order (matching ridge_points'
        # local indices), same convention SnapData.vor already uses for
        # this same field.
        global_idx = id_to_index[gas_ids_chunk]

        # Halo/ghost cells: the chunk is its sector's own (core) cells plus a
        # padding of neighbouring-sector cells. The padding is kept in the
        # graph as context for core cells near the sector edge, but only the
        # core cells' predictions are kept (the padding cells' neighbourhoods
        # are cut off at the chunk's outer edge) -- each cell is predicted
        # exactly once, by the one sector that owns it (gas_ids_use).
        core = np.isin(gas_ids_chunk, vor_data['gas_ids_use'])

        # Same long-edge cut as SnapData.vor (skipped when there is no cut,
        # distance_threshold=np.inf). Spurious edges across the chunk's outer
        # boundary only join the outermost padding cells, so they don't reach
        # core-cell predictions as long as the padding is deeper than the
        # model's 2 hops.
        if np.isfinite(distance_threshold):
            delta = pos[global_idx[ridge_points[:, 0]]] - pos[global_idx[ridge_points[:, 1]]]
            ridge_points = ridge_points[np.sum(delta**2, axis=1) < distance_threshold**2]

        edge_index = torch.tensor(ridge_points, dtype=torch.long)
        edge_index = to_undirected(edge_index.t().contiguous(), num_nodes=len(gas_ids_chunk))

        phy_cons_chunk = phy_cons[:, global_idx]
        node_features = torch.tensor(phy_cons_chunk.T, dtype=torch.float32)
        graph_data = Data(x=node_features, edge_index=edge_index)
        return graph_data, global_idx, core
    
    @staticmethod
    def prepare(phy_cons, ridge_points):        
        edge_index = torch.tensor(ridge_points, dtype=torch.long)
        edge_index = to_undirected(edge_index.t().contiguous())
        node_features = torch.tensor(phy_cons.T, dtype=torch.float32)
        graph_data = Data(x=node_features, edge_index=edge_index)
        return graph_data
        
        
class ProcessingImage():
    def __init__(self, i_ImageData, image_config):
        self.image = i_ImageData
        self.config = image_config

    def process(self):
        self.image.data = self.image.raw.copy()
        self.image.data[np.isnan(self.image.data) | np.isinf(self.image.data) | (self.image.data < 0)] = 0
        if self.config.align:
            self._align()

    def _align(self):
        from sklearn.decomposition import PCA
        valid_mask = binary_fill_holes(self.image.data != 0).astype(int)
        coords = np.argwhere(valid_mask > 0)
        pca = PCA(n_components=2).fit(coords)
        angle = np.arctan2(*pca.components_[0])

        rotated = rotate(self.image.data, angle/np.pi*180-90, order = 1)
        rows = np.any(rotated != 0, axis=1)
        cols = np.any(rotated != 0, axis=0)
        rmin, rmax = np.where(rows)[0][[0, -1]]
        cmin, cmax = np.where(cols)[0][[0, -1]]
        self.image.data = rotated[rmin:rmax+1, cmin:cmax+1]

    def prepare(self):
        # No more multiscale Gaussian normalization -- process_image()/
        # select() (see knock.py) work directly on the model's continuous
        # probability map, so this just needs one plain graph from the
        # (cleaned, optionally aligned) image data.
        iy, ix = self.image.valid_pixels
        edge_index = torch.tensor(self.image.neighbors.T, dtype=torch.long)
        edge_index = to_undirected(edge_index)
        intensities = self.image.data[iy, ix]
        scaler = RobustScaler()
        features = scaler.fit_transform(np.log(intensities).reshape(-1, 1))
        node_features = torch.tensor(features, dtype=torch.float32)
        return [Data(x=node_features, edge_index=edge_index)]

def _gat_chunked(conv, x, edge_index, chunk_size):
    """GATv2Conv(x, edge_index) evaluated chunk_size TARGET nodes at a time --
    numerically the same result, but peak memory is bounded by the edges into
    one chunk instead of all [num_edges, heads, C] per-edge tensors at once.
    Each chunk is a bipartite call (sources it needs -> its targets); attention
    is softmaxed over a target's incoming edges, all of which are in its chunk."""
    N = x.size(0)
    if conv.add_self_loops:
        # GATv2Conv's own self-loop insertion assumes non-bipartite input, so
        # replicate it once on the full graph and switch it off for the chunks.
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
    dst_sorted, order = edge_index[1].sort()
    src_sorted = edge_index[0][order]
    bounds = torch.searchsorted(dst_sorted, torch.arange(0, N + chunk_size, chunk_size,
                                                         device=x.device).clamp_(max=N))
    out, saved = [], conv.add_self_loops
    conv.add_self_loops = False
    try:
        for c, start in enumerate(range(0, N, chunk_size)):
            stop = min(start + chunk_size, N)
            lo, hi = bounds[c].item(), bounds[c + 1].item()
            src, inv = src_sorted[lo:hi].unique(return_inverse=True)
            local_ei = torch.stack([inv, dst_sorted[lo:hi] - start])
            out.append(conv((x[src], x[start:stop]), local_ei))
    finally:
        conv.add_self_loops = saved
    return torch.cat(out)

class _ChunkedGAT(torch.nn.Module):
    def __init__(self, conv, chunk_size):
        super().__init__()
        self.conv, self.chunk_size = conv, chunk_size

    def forward(self, x, edge_index):
        return _gat_chunked(self.conv, x, edge_index, self.chunk_size)

class BubbleClassifier:
    def __init__(self, model_name: str, 
                 processing_config: Optional[Union[SnapConfig, ImageConfig]] = None,
                 device: Optional[str] = None, verbose: bool = True):
        """
        Classify bubbles using a trained GNN model.

        Parameters
        ----------
        model_name : str
            Name of trained model. Use `list_models()` to see available options.
        processing_config : SnapConfig or ImageConfig
            Configuration for preprocessing and classification:

            **SnapConfig** (for 3D simulation snapshots):
                - z_bin_size (float, default=0.05): Vertical bin size for profile normalization
                - R_bin_size (float, default=2): Radial bin size for profile normalization
                - normalize (bool, default=True): Apply vertical profile normalization (disable for non-disk geometries)
                - reference_density (float, default=3.65755553e-25): Density at R = 8 kpc, z = 0 kpc that
                  scales density when normalize=False (same units as the snapshot density)
                - save_scaler (bool, default=True): Save fitted scaler for reuse
                - n_jobs (int, default=6): Parallel jobs for batch classification
                - force_recompute (bool, default=False): Recompute even if results exist

            **ImageConfig** (for 2D observational images):
                - align (bool, default=False): PCA-align the image to minimize blank regions before detection
                - detection_threshold (float, default=0.5): Used by the SnapData/3D path only --
                  aerate_image() no longer binarizes its probability map (see knock.py's
                  extract_bubble_tree()/select() instead), so this has no effect on images
                - save_scaler (bool, default=False): Save the fitted feature scaler for reuse
                - batch_size (int, default=500000): Batch size for NeighborLoader during inference

        device : str, optional
            PyTorch device ('cuda' or 'cpu'). Auto-detected if not specified.
        verbose : bool, default=True
            Show logging info
        """
        setup_logging(verbose)
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.config = ModelConfig(model_name=model_name,
                                  device=self.device,
                                  processing_config=processing_config)
        self.detection_threshold = processing_config.detection_threshold
        self.required_features = self.config.get_required_features()
        self._model = None
        self._model_lock = threading.Lock()   # aerate_snapshot's joblib threads share this
        
    @classmethod
    def list_models(cls, **kwargs):
        from .registry import ModelRegistry
        return ModelRegistry().list_models(**kwargs)
    
    @property
    def model(self):
        if self._model is None:
            with self._model_lock:
                # re-checked under the lock: threads that queued behind the
                # first one find the model already loaded and skip loading it
                if self._model is None:
                    logger.info(f"-----> loading model {self.config.model_name} ...")
                    self._model = self.config.load_model()
                    logger.info(f"   ✔   model loaded")
                    logger.info(f"   ·   features: {self.required_features}")
                    logger.info(f"   ·   device: {self.device}")
        return self._model
    
    def predict(self, graph_data):
        graph_data = graph_data.to(self.device)
        with torch.no_grad():
            output = self.model(graph_data)
            probs = torch.softmax(output, dim=1)
        return probs[:, 0].cpu().numpy()

    def predict_snapshot(self, graph_data):
        # Private copy: aerate_snapshot() runs this from several joblib threads
        # sharing self.model, and the GAT swap must not leak between them.
        model = copy.deepcopy(self.model)
        chunk_size = self.config.processing_config.batch_size
        gats = [(parent, name, child) for parent in model.modules()
                for name, child in parent.named_children() if isinstance(child, GATv2Conv)]
        for parent, name, child in gats:
            setattr(parent, name, _ChunkedGAT(child, chunk_size))
        with torch.no_grad():
            output = model(graph_data.to(self.device))
        return torch.softmax(output, dim=1)[:, 0].cpu().numpy()

    def predict_batch(self, graph_data):
        loader = NeighborLoader(graph_data, num_neighbors=[8, 8], batch_size=self.config.processing_config.batch_size)
        all_probs = np.zeros(graph_data.num_nodes)
        for batch in loader:
            batch = batch.to(self.device)
            with torch.no_grad():
                output = self.model(batch)
                probs = torch.sigmoid(output)
            all_probs[batch.n_id[:batch.batch_size]] = probs[:batch.batch_size].cpu().numpy().squeeze()
        return all_probs
    
    def predict_image(self, graph_data):
        prob_list = []
        for data_i in graph_data:
            probs = self.predict_batch(data_i)
            prob_list.append(probs)
        return np.max(np.stack(prob_list), axis=0)
    
    @staticmethod
    def save_results(gas_ids, gas_cfd, save_pt, snap_num, model_name):
        logger.info('●  ●  ● aerated ●  ●  ●')
        logger.info('-----> saving the bubbles ... ')
        with h5py.File(save_pt, 'w') as f:
            f.create_dataset('gas_ids', data=gas_ids, dtype='u4', 
                             compression='gzip', compression_opts = 4, chunks=True)
            f.create_dataset('confidence', data=gas_cfd, dtype='f4',
                             compression='gzip', compression_opts = 4, chunks=True)
            f.attrs['snapshot'] = snap_num
            f.attrs['model_name'] = model_name
        logger.info(f'   ✔   saved to {save_pt}')
    
    def aerate_snapshot(self, i_SnapData, save_results):
        save_pt = i_SnapData._file_config.bubble_file(i_SnapData.snap_num, self.config.model_name)
        i_SnapData.inner_results_path = Path(save_pt)
        if os.path.exists(save_pt) and not self.config.processing_config.force_recompute:
            logger.info(f"●  ●  ● aerated ●  ●  ●\n bubbles for snapshot {i_SnapData.snap_num} "
                        f" with model '{self.config.model_name}' already exist at:\n  {save_pt}\n skipping computation ...")
            with h5py.File(save_pt, 'r') as f:
                confidence = f['confidence'][()]
            i_SnapData._set_inner_bubble(confidence, self.detection_threshold)
            return 
        
        preparator = ProcessingSnapshot(i_SnapData, self.config.processing_config)
        phy_cons = preparator.prepare_features(self.required_features)        
        confidence = np.zeros(i_SnapData.num_particles)

        if not i_SnapData.no_vor_file:
            voronoi_files = i_SnapData.vor_files
            n_jobs = min(effective_n_jobs(self.config.processing_config.n_jobs), len(voronoi_files))
            id_to_index = i_SnapData.map_ids_to_indices()
            logger.info(f" ◦  ○ ◎ aerating: {len(voronoi_files)} Voronoi chunks with {n_jobs} parallel jobs ... ◎ ○  ◦ ")

            def process_chunk(vor_file):
                graph_data, global_idx, core = ProcessingSnapshot.prepare_chunk(
                    id_to_index, phy_cons, vor_file, i_SnapData.pos, i_SnapData.distance_threshold)
                probs = self.predict_snapshot(graph_data)
                return probs[core], global_idx[core]

            # Batch classify bubbles for each Voronoi chunk. Each torch op
            # otherwise uses all cores, so n_jobs threads would oversubscribe
            # the CPU n_jobs-fold -- split the cores between the jobs instead.
            torch_threads = torch.get_num_threads()
            torch.set_num_threads(max(1, torch_threads // n_jobs))
            try:
                results = Parallel(n_jobs=n_jobs, prefer="threads", verbose=10)(delayed(process_chunk)(vf) for vf in voronoi_files)
            finally:
                torch.set_num_threads(torch_threads)
            for probs, global_idx in results:
                confidence[global_idx] = probs
        else:
            logger.info(f" ◦  ○ ◎ aerating ◎ ○  ◦ ")
            graph_data = ProcessingSnapshot.prepare(phy_cons, i_SnapData.vor)
            confidence = self.predict_snapshot(graph_data)
            
        i_SnapData._set_inner_bubble(confidence, self.detection_threshold)
        if save_results:
            BubbleClassifier.save_results(i_SnapData.id, confidence, save_pt, i_SnapData.snap_num, self.config.model_name)
        return
    
    def aerate_image(self, image_data, preprocess_only = False):
        preparator = ProcessingImage(image_data, self.config.processing_config)
        preparator.process()
        if preprocess_only:
            return
        logger.info(f"◦ ○ ◎ aerating with a batch size of {self.config.processing_config.batch_size} ... ◎ ○ ◦")

        graph_data = preparator.prepare()
        probs = self.predict_image(graph_data)
        prob_map = np.zeros(image_data.data.shape, dtype = float)
        iy, ix = image_data.valid_pixels
        prob_map[iy, ix] = probs
        # No more threshold->binary mask here -- knock.py's
        # BubbleExtractor._extract_image_bubbles() builds the bubble tree
        # directly from this continuous probability map instead.
        image_data.prob_map = prob_map
        logger.info('●  ●  ● aerated ●  ●  ● ')
        return
