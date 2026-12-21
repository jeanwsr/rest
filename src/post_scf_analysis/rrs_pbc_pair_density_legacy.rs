//! Response-ready local density expansion and periodic Coulomb kernel data.
//!
//! Raw three-center integrals exist for one retained atom pair at a time. The
//! existing native libcint path evaluates them; rest_tensors/LAPACK/BLAS fits
//! their densities before coefficients are streamed into HDF5. No raw integral
//! array or local metric is persisted by this representation.

use super::*;
#[path = "rrs_pbc_pair_fit.rs"]
mod fit;

fn create_coefficients(group: &hdf5::Group, nrows: usize, naux: usize)
    -> Result<hdf5::Dataset, Error>
{
    if nrows == 0 || naux == 0 { return Err("density expansion needs nonempty dimensions".into()); }
    // HDF5 chunks have a 32-bit byte length; this is a format constraint,
    // not a limit on the whole dataset. Ordinary auxiliary rows use a whole
    // row chunk, avoiding padding overhead when compression is unavailable.
    let chunk_columns=naux.min(u32::MAX as usize/std::mem::size_of::<f64>());
    let mut builder = group.new_dataset::<f64>().shape([nrows, naux])
        .chunk([1, chunk_columns]);
    if hdf5::filters::deflate_available() { builder = builder.shuffle().deflate(1); }
    Ok(builder.create("coefficients")?)
}

fn write_rows(dataset: &hdf5::Dataset, first: usize, nrows: usize, naux: usize,
              values: &[f64]) -> Result<(), Error> {
    let shape=dataset.shape();
    if values.len() != nrows.checked_mul(naux).ok_or("density row block overflow")?
        || shape.len()!=2 || shape[1]!=naux
        || first.checked_add(nrows).map_or(true, |last| last > shape[0]) {
        return Err("density coefficient row block has incompatible dimensions".into());
    }
    for row in 0..nrows {
        dataset.write_slice(&values[row*naux..(row+1)*naux], (first+row, ..))?;
    }
    Ok(())
}

pub(super) fn export_response(file: &hdf5::File, mol: &Molecule, run: &PairRun,
                             response_json: &[u8]) -> Result<(), Error> {
    check_input(mol)?;
    if !mol.ctrl.pbc_coulomb_enabled(&mol.geom) { return Ok(()); }
    if run.lattice.len()!=3 || run.lattice.iter().any(|r|r.len()!=3)
        || run.positions.iter().any(|r|r.len()!=3) {
        return Err("invalid response geometry for fitted-density export".into());
    }
    let lattice:Mat3=std::array::from_fn(|i|std::array::from_fn(|j|run.lattice[i][j]));
    let aux=auxiliary_domain(mol,run,&lattice)?;
    let near_plan=near_field_plan(&aux,&lattice,mol.ctrl.pbc_coulomb_near_layers)?;
    let (bases,mixtures,raw_components)=components(mol,run,&lattice)?;
    let mut groups:BTreeMap<PairKey,Vec<(&ComponentKey,f64)>>=BTreeMap::new();
    for (component,&weight) in &mixtures { groups.entry(component.pair).or_default().push((component,weight)); }
    let offsets=&run.pair_model.cell_ao_offsets;
    let pair_count=run.pair_model.pairs.iter().try_fold(0usize, |n,pair| {
        let na=offsets[pair.key.a+1].checked_sub(offsets[pair.key.a])?;
        let nb=offsets[pair.key.b+1].checked_sub(offsets[pair.key.b])?;
        n.checked_add(na.checked_mul(nb)?)
    }).ok_or("density coefficient row count overflow")?;
    if pair_count==0 { return Err("empty retained density support".into()); }
    let largest_pair=run.pair_model.pairs.iter().try_fold(0usize, |n,pair| {
        let size=(offsets[pair.key.a+1]-offsets[pair.key.a])
            .checked_mul(offsets[pair.key.b+1]-offsets[pair.key.b])?;
        Some(n.max(size))
    }).ok_or("density atom-pair size overflow")?;
    let metric_size=aux.nao.checked_mul(aux.nao).ok_or("density metric size overflow")?;
    let block_size=largest_pair.checked_mul(aux.nao).ok_or("density block size overflow")?;
    // Explicit user budget remains meaningful, but there is no fixed resource
    // ceiling. The estimate includes eigensolver/factor scratch and two row
    // blocks. It is an export working estimate, not a total process RSS bound.
    let work_elements=metric_size.checked_mul(8)
        .and_then(|n|block_size.checked_mul(2).and_then(|b|n.checked_add(b)))
        .and_then(|n|aux.nao.checked_mul(32).and_then(|b|n.checked_add(b)))
        .and_then(|n|pair_count.checked_mul(4).and_then(|b|n.checked_add(b)))
        .ok_or("density fitting workspace size overflow")?;
    let work_bytes=byte_count::<f64>(work_elements)?;
    let budget=memory_budget(mol)?;
    let shell_available=remaining_budget(budget,work_bytes,"fitted-density export working estimate")?;
    let mut metric=filled_vec(metric_size,0.0,"local fitting metric")?;
    for (i,left) in aux.shells.iter().enumerate() { for right in &aux.shells[..=i] {
        let mut native=Native::new();
        native.append_shell(left.number,left.center,&left.shell)?;
        native.append_shell(right.number,right.center,&right.shell)?;
        let ni=left.shell.size();let nj=right.shell.size();
        let buffer=shell_integral(&native,Integral::Metric,&[ni,nj],shell_available)?;
        for j in 0..nj { for i in 0..ni {
            let row=left.domain_offset+i;let col=right.domain_offset+j;
            metric[row*aux.nao+col]=buffer[i+ni*j];
            metric[col*aux.nao+row]=buffer[i+ni*j];
        }}
    }}
    let mut auxiliary_moments=filled_vec(aux.nao.checked_mul(4).ok_or("auxiliary moments overflow")?,0.0,"auxiliary moments")?;
    for p in 0..aux.nao {
        auxiliary_moments[4*p]=aux.charge[p];
        auxiliary_moments[4*p+1..4*p+4].copy_from_slice(&aux.dipole[p]);
    }
    let projector=fit::FitProjector::new(metric,aux.nao,auxiliary_moments,mol.ctrl.pbc_coulomb_fit_rcond)?;
    let group=file.create_group("coulomb_ri")?;
    group.new_attr::<u32>().create("schema_version")?.write_scalar(&2u32)?;
    group.new_attr::<u8>().create("complete")?.write_scalar(&0u8)?;
    write_string(&group,"schema","rest.rrs_pbc.coulomb_ri.v2")?;
    write_string(&group,"kernel","full_coulomb")?;
    write_string(&group,"boundary","open_transverse_1d")?;
    write_string(&group,"definition","constrained_density_expansion")?;
    write_string(&group,"matrix_order","C")?;
    let dataset=create_coefficients(&group,pair_count,aux.nao)?;
    let mut pair_indices=Vec::new();reserve(&mut pair_indices,pair_count,"density pair indices")?;
    let mut pair_charge=Vec::new();reserve(&mut pair_charge,pair_count,"density pair charges")?;
    let mut pair_dipole=Vec::new();reserve(&mut pair_dipole,pair_count,"density pair dipoles")?;
    let mut first_row=0usize;let mut charge_overlap_error=0.0_f64;
    let mut moment_error=0.0_f64;
    let mut quality=fit::QualityAudit::default();
    quality.recommended_layers("pbc_coulomb_aux_layers",aux.half_width as usize,aux.required_half_width)?;
    quality.recommended_layers("pbc_coulomb_near_layers",near_plan.exported_half_width,near_plan.minimum_exported_half_width)?;
    let mut selected_calls=0usize;let mut moment_calls=0usize;
    let blocks:BTreeMap<_,_>=run.pair_model.real_space_blocks.iter().map(|b|(b.r,b)).collect();
    let cell_nao=*offsets.last().ok_or("missing cell AO offsets")?;
    for pair in &run.pair_model.pairs {
        let left_nao=offsets[pair.key.a+1]-offsets[pair.key.a];
        let right_nao=offsets[pair.key.b+1]-offsets[pair.key.b];
        let nrows=left_nao.checked_mul(right_nao).ok_or("density row count overflow")?;
        let mut raw=filled_vec(nrows.checked_mul(aux.nao).ok_or("density raw block overflow")?,0.0,"one atom-pair three-center block")?;
        let mut moments=filled_vec(nrows.checked_mul(4).ok_or("density moments overflow")?,0.0,"one atom-pair moments")?;
        let parts=groups.get(&pair.key).ok_or("retained density pair has no native components")?;
        for &(component,weight) in parts {
            let left=&bases[component.left_basis];let right=&bases[component.right_basis];
            if left.nao!=left_nao || right.nao!=right_nao {return Err("native density component AO layout differs from target".into());}
            for a in &left.shells { for b in &right.shells {
                let na=a.size();let nb=b.size();
                let mut native=Native::new();
                native.append_shell(left.number,from_bits(component.left_center),a)?;
                native.append_shell(right.number,from_bits(component.right_center),b)?;
                let charge=shell_integral(&native,Integral::Overlap,&[na,nb],shell_available)?;
                let dipole=shell_integral(&native,Integral::Position,&[na,nb,3],
                    remaining_budget(shell_available,byte_count::<f64>(charge.len())?,"density moment buffers")?)?;
                moment_calls=moment_calls.checked_add(2).ok_or("density moment call count overflow")?;
                for j in 0..nb { for i in 0..na {
                    let row=(a.offset+i)*right_nao+b.offset+j;
                    moments[4*row]+=weight*charge[i+na*j];
                    for d in 0..3 {moments[4*row+d+1]+=weight*dipole[i+na*(j+nb*d)];}
                }}
                drop(charge);drop(dipole);drop(native);
                for auxiliary in &aux.shells {
                    let mut native=Native::new();
                    native.append_shell(left.number,from_bits(component.left_center),a)?;
                    native.append_shell(right.number,from_bits(component.right_center),b)?;
                    native.append_shell(auxiliary.number,auxiliary.center,&auxiliary.shell)?;
                    let nc=auxiliary.shell.size();
                    let buffer=shell_integral(&native,Integral::ThreeCenter,&[na,nb,nc],shell_available)?;
                    selected_calls=selected_calls.checked_add(1).ok_or("density integral call count overflow")?;
                    for c in 0..nc { for j in 0..nb { for i in 0..na {
                        let row=(a.offset+i)*right_nao+b.offset+j;
                        raw[row*aux.nao+auxiliary.domain_offset+c]+=weight*buffer[i+na*(j+nb*c)];
                    }}}
                }
            }}
        }
        if moments.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite accumulated native density moments".into());
        }
        let block=blocks.get(&pair.key.r).ok_or("density pair has no overlap R block")?;
        for i in 0..left_nao {for j in 0..right_nao {
            let row=i*right_nao+j;
            let ai=offsets[pair.key.a]+i;let aj=offsets[pair.key.b]+j;
            let expected=block.overlap[ai+cell_nao*aj];
            if !expected.is_finite() { return Err("nonfinite target overlap in density fit".into()); }
            let error=(moments[4*row]-expected).abs();
            quality.observe("density_charge_overlap", "density_export",
                "native density charge differs from S(R); using S(R) as the charge constraint",
                error,5e-10,json!({"r":pair.key.r,"a":pair.key.a,"b":pair.key.b,"row":row}))?;
            charge_overlap_error=charge_overlap_error.max(error);
            // Match the previous Python fit's charge target exactly. Dipoles
            // use native moments of this same symmetrized density, then the
            // reader independently verifies them against its Gaussian model.
            moments[4*row]=expected;
            pair_indices.push([pair.key.r[0],pair.key.r[1],pair.key.r[2],checked_i32(ai)?,checked_i32(aj)?]);
            pair_charge.push(expected);
            pair_dipole.push([moments[4*row+1],moments[4*row+2],moments[4*row+3]]);
        }}
        let (coefficients,error)=projector.fit_rows(raw,nrows,&moments)?;
        moment_error=moment_error.max(error);
        write_rows(&dataset,first_row,nrows,aux.nao,&coefficients)?;
        first_row=first_row.checked_add(nrows).ok_or("density written row count overflow")?;
    }
    if first_row!=pair_count {return Err("incomplete density coefficient row coverage".into());}
    let mut fit_audit=projector.audit();
    fit_audit["charge_dipole_max_scaled_error"]=json!(moment_error);
    fit_audit["finite_q_witness_performed"]=json!(false);
    fit_audit["finite_q_witness_location"]=json!("mandatory check on load in tools4pbc before any response");
    fit_audit["witness_is_global_error_bound"]=json!(false);
    quality.include(&fit_audit);quality.write_to(&mut fit_audit);
    write_json(&group,"fit_audit_json",&fit_audit)?;
    // The local fitting metric and factor are no longer needed. Only a
    // reusable density representation, not raw 2c/3c fitting arrays, survives.
    drop(projector);
    let near_bytes=byte_count::<f64>(near_plan.matrix_size)?;
    let near_available=remaining_budget(budget,near_bytes,"periodic kernel real-space coefficients")?;
    let near=near_field_integrals(&near_plan,&aux,&lattice,near_available)?;
    write_kernel_and_density_metadata(&group,&aux,&near_plan,&near,response_json,
        &pair_indices,&pair_charge,&pair_dipole)?;
    let coefficient_bytes=pair_count.checked_mul(aux.nao).and_then(|n|n.checked_mul(8))
        .ok_or("density coefficient byte count overflow")?;
    let metric_calls=aux.shells.len().checked_add(1).and_then(|n|n.checked_mul(aux.shells.len()))
        .map(|n|n/2).ok_or("density metric call count overflow")?;
    let total_calls=selected_calls.checked_add(moment_calls).and_then(|n|n.checked_add(metric_calls))
        .and_then(|n|n.checked_add(near_plan.shell_calls)).ok_or("density total call count overflow")?;
    let mut export_audit=json!({
        "schema":"rest.rrs_pbc.coulomb_density_audit.v2",
        "kernel":"1/r12; libcint range omega exactly zero",
        "fit_representation":"charge/dipole constrained local auxiliary density coefficients",
        "raw_integrals_saved":false,"metric_saved":false,"fit_applied":true,
        "raw_integral_peak_rows":largest_pair,"written_density_rows":pair_count,
        "domain_aux_count":aux.nao,"primitive_aux_count":aux.primitive_nao,
        "auxiliary_required_half_width":aux.required_half_width,
        "auxiliary_requested_half_width":mol.ctrl.pbc_coulomb_aux_layers,
        "auxiliary_exported_half_width":aux.half_width,
        "finite_fit_domain":true,"domain_convergence_not_established":true,
        "raw_density_components":raw_components,"bitwise_deduplicated_density_components":mixtures.len(),
        "metric_shell_calls":metric_calls,"selected_three_center_shell_calls":selected_calls,
        "pair_moment_1e_shell_calls":moment_calls,"near_field_2c_shell_calls":near_plan.shell_calls,
        "total_native_shell_calls":total_calls,
        "pair_density_charge_vs_exported_overlap_max_error":charge_overlap_error,
        "coefficient_logical_bytes":coefficient_bytes,
        "coefficient_storage_bytes":dataset.storage_size(),
        "coefficient_storage":"chunked float64; lossless shuffle/deflate when available; no coefficient sparsification",
        "export_working_estimate_bytes":work_bytes,"export_allowance_bytes":budget,
        "near_field_decomposition":{
            "definition":"D_R=(A0|B_R)_original-(A0_tilde|B_R_tilde)_smooth; both endpoints smoothed",
            "physical_kernel":"full 1/r12; stored differences are periodic-kernel coefficients, not raw metrics",
            "beta_bohr_inverse_squared":near_plan.beta,
            "nominal_half_width":near_plan.nominal_half_width,
            "minimum_exported_half_width":near_plan.minimum_exported_half_width,
            "exported_half_width":near_plan.exported_half_width,
            "periodic_reassembly":"V(q)=V_smooth_FT(q)+sum_R exp(+i q dot R) D_R; postprocessing"},
        "arbitrary_q_supported":true,"four_center_integrals":false,
        "binding":"source_response_basis_json binds exact electronic model and retained density rows"
    });
    quality.write_to(&mut export_audit);
    write_json(&group,"audit_json",&export_audit)?;
    group.new_attr::<u8>().create("quality_passed")?.write_scalar(&u8::from(export_audit["quality_passed"]==true))?;
    file.flush()?;
    group.attr("complete")?.write_scalar(&1u8)?;
    file.flush()?;
    println!("RRS Coulomb response representation: fitted {pair_count} density rows over {} auxiliary functions; raw integrals not saved",aux.nao);
    Ok(())
}

pub(super) fn write_kernel_and_density_metadata(group:&hdf5::Group,aux:&AuxDomain,
    near_plan:&NearFieldPlan,near:&NearFieldOutput,response_json:&[u8],
    pair_indices:&[[i32;5]],pair_charge:&[f64],pair_dipole:&[Vec3]) -> Result<(),Error> {
    group.new_dataset::<i32>().shape([pair_indices.len(),5]).create("pair_indices")?.write_raw(&flatten_rows(pair_indices)?)?;
    group.new_dataset::<i32>().shape([aux.nao,3]).create("aux_cell_indices")?.write_raw(&flatten_rows(&aux.cell_indices)?)?;
    group.new_dataset::<i32>().shape(aux.nao).create("primitive_aux_indices")?.write_raw(&aux.primitive_indices)?;
    group.new_dataset::<i32>().shape(aux.nao).create("aux_primitive_atoms")?.write_raw(&aux.primitive_atoms)?;
    group.new_dataset::<f64>().shape(aux.nao).create("aux_charge")?.write_raw(&aux.charge)?;
    group.new_dataset::<f64>().shape([aux.nao,3]).create("aux_dipole")?.write_raw(&flatten_rows(&aux.dipole)?)?;
    group.new_dataset::<f64>().shape(pair_indices.len()).create("pair_density_charge")?.write_raw(pair_charge)?;
    group.new_dataset::<f64>().shape([pair_indices.len(),3]).create("pair_density_dipole")?.write_raw(&flatten_rows(pair_dipole)?)?;
    group.new_dataset::<u8>().shape(response_json.len()).create("source_response_basis_json")?.write_raw(response_json)?;
    group.new_dataset::<i32>().shape([near.translations.len(),3]).create("near_field_R_indices")?.write_raw(&flatten_rows(&near.translations)?)?;
    group.new_dataset::<f64>().shape([near.translations.len(),aux.primitive_nao,aux.primitive_nao])
        .create("near_field_correction")?.write_raw(&near.correction)?;
    group.new_dataset::<f64>().shape(near.translations.len()).create("near_field_max_abs")?.write_raw(&near.maximum_abs_by_translation)?;
    write_json(group,"aux_basis_json",&json!({"cint_type":"spheric","cint_atm":aux.native.atm,"cint_bas":aux.native.bas,"cint_env":aux.native.env,
        "nao":aux.nao,"shell_ao_ranges":aux.shell_ranges,"length_unit":"bohr","native_radial_coefficients":true,
        "center_layout":"one native center record per shell; repeated coordinates are intentional"}))?;
    write_json(group,"primitive_aux_basis_json",&json!({"cint_type":"spheric","cint_atm":aux.primitive_native.atm,"cint_bas":aux.primitive_native.bas,
        "cint_env":aux.primitive_native.env,"nao":aux.primitive_nao,"shell_ao_ranges":aux.primitive_shell_ranges,"length_unit":"bohr","native_radial_coefficients":true}))?;
    write_json(group,"smooth_aux_basis_json",&json!({"cint_type":"spheric","cint_atm":near_plan.smooth_native.atm,"cint_bas":near_plan.smooth_native.bas,
        "cint_env":near_plan.smooth_native.env,"nao":aux.primitive_nao,"shell_ao_ranges":aux.primitive_shell_ranges,"length_unit":"bohr","native_radial_coefficients":true,
        "beta_bohr_inverse_squared":near_plan.beta,"coefficient_rule":"multipole-preserving smooth auxiliary functions"}))?;
    Ok(())
}
