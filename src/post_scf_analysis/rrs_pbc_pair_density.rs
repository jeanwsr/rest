//! Response density export with a symmetry-packed default and preserved v2 path.
use super::*;
#[path = "rrs_pbc_pair_density_legacy.rs"]
mod legacy;
#[path = "rrs_pbc_pair_density_symmetry.rs"]
mod symmetry;

pub(super) fn export_response(file: &hdf5::File, mol: &Molecule, run: &PairRun,
                             response_json: &[u8]) -> Result<(), Error> {
    if mol.ctrl.pbc_response_symmetry {
        symmetry::export_response(file, mol, run, response_json)
    } else {
        legacy::export_response(file, mol, run, response_json)
    }
}
