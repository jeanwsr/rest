//! Symmetry-only v3 storage. The full finite-domain fitting metric and its
//! global rank/constraint policy are unchanged. Only independent R=0 products
//! are fitted; a verified pointwise crystal involution removes forbidden blocks.
use super::*;
use std::io::Write;
use std::process::{Command, Stdio};
use rest_tensors::matrix_blas_lapack::_dgemm_full;
use rest_tensors::MatrixFull;
#[path = "rrs_pbc_pair_fit.rs"]
mod fit;

#[derive(Deserialize)]
struct AngularBasis { transform: Vec<Vec<f64>>, parities: Vec<i32> }
#[derive(Deserialize)]
struct AuxBasis { start: usize, size: usize, transform: Vec<Vec<f64>>, parities: Vec<i32> }
#[derive(Deserialize)]
struct Block {
    r: [i32;3], a: usize, b: usize, first_row: usize, nleft: usize, nright: usize,
    representative: usize, transpose: bool, row_indices: Vec<usize>, value_offset: usize, value_count: usize,
}
#[derive(Deserialize)]
struct Plan {
    schema: String, periodic_dim: usize, orbitals: Vec<AngularBasis>, auxiliary_shells: Vec<AuxBasis>,
    auxiliary_parities: Vec<i32>, nrows: usize, naux: usize, packed_size: usize, blocks: Vec<Block>,
}

fn make_plan(mol:&Molecule,run:&PairRun,lattice:&Mat3,aux:&AuxDomain,
             mixtures:&BTreeMap<ComponentKey,f64>)->Result<(Plan,serde_json::Value),Error> {
    let operations=resolve_operations(mol,run,lattice)?;
    let candidates:Vec<_>=operations.iter().filter_map(|op|op.affine.first().map(|t|
        json!({"cartesian":op.cartesian,"affine":t}))).collect();
    let mut points:BTreeSet<[u64;3]>=BTreeSet::new();
    for component in mixtures.keys() {points.insert(component.left_center);points.insert(component.right_center);}
    for shell in &aux.shells {points.insert(bits(shell.center));}
    let input=json!({"periodic_dim":mol.geom.pbc_dim,"operations":candidates,
        "centers":points.into_iter().map(from_bits).collect::<Vec<_>>(),
        "orbital_layout":run.orbital_layout,
        "auxiliary_shells":aux.shells.iter().map(|s|json!({"start":s.domain_offset,
            "angular":s.shell.l,"nctr":s.shell.nctr,"center":s.center})).collect::<Vec<_>>(),
        "pairs":run.pair_model.pairs.iter().map(|p|json!({"r":p.key.r,"a":p.key.a,"b":p.key.b})).collect::<Vec<_>>()});
    let interpreter=std::env::var("REST_PYTHON").ok().filter(|s|!s.is_empty())
        .or_else(crate::post_scf_analysis::rrs_pbc::find_current_python)
        .ok_or("Python was not found; activate rest-env")?;
    let script=format!("{}\nimport sys,json\nprint(json.dumps(make_plan(json.load(sys.stdin)), allow_nan=False))\n",
        include_str!("rrs_pbc_density_symmetry.py.inc"));
    let mut child=Command::new(&interpreter).arg("-c").arg(script)
        .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    child.stdin.take().ok_or("missing symmetry planner input pipe")?.write_all(serde_json::to_string(&input)?.as_bytes())?;
    let result=child.wait_with_output()?;
    if !result.status.success() {return Err(format!("density symmetry plan failed: {}",String::from_utf8_lossy(&result.stderr)).into());}
    let value:serde_json::Value=serde_json::from_slice(&result.stdout)?;
    let plan:Plan=serde_json::from_value(value.clone())?;
    if plan.schema!="rest.rrs_pbc.coefficient_symmetry.v1" || plan.periodic_dim!=mol.geom.pbc_dim
        || !matches!(plan.periodic_dim,1|2) || plan.naux!=aux.nao || plan.blocks.len()!=run.pair_model.pairs.len()
        || plan.orbitals.len()!=run.positions.len() || plan.packed_size==0 {
        return Err("density symmetry planner returned incompatible dimensions".into());
    }
    let mut first=0usize;let mut packed=0usize;
    for (ib,(b,p)) in plan.blocks.iter().zip(&run.pair_model.pairs).enumerate() {
        let nr=b.nleft.checked_mul(b.nright).ok_or("symmetry block overflow")?;
        if (b.r,b.a,b.b)!=(p.key.r,p.key.a,p.key.b) || b.first_row!=first || b.representative>=plan.blocks.len()
            || b.nleft!=run.pair_model.cell_ao_offsets[b.a+1]-run.pair_model.cell_ao_offsets[b.a]
            || b.nright!=run.pair_model.cell_ao_offsets[b.b+1]-run.pair_model.cell_ao_offsets[b.b] {
            return Err("density symmetry block disagrees with retained pair support".into());
        }
        first=first.checked_add(nr).ok_or("density row overflow")?;
        if b.representative==ib {
            if b.value_offset!=packed || b.transpose || b.row_indices.iter().any(|&r|r>=nr) {return Err("invalid independent symmetry block".into());}
            packed=packed.checked_add(b.value_count).ok_or("packed symmetry size overflow")?;
        } else {
            let p=&plan.blocks[b.representative];
            if b.r!=[0;3] || p.r!=[0;3] || (b.a,b.b)!=(p.b,p.a) || !b.transpose || b.value_count!=0 {
                return Err("only zero-cell exchange can alias a finite-domain density block".into());
            }
        }
    }
    if first!=plan.nrows || packed!=plan.packed_size || plan.auxiliary_parities.len()!=plan.naux {
        return Err("density symmetry plan is incomplete".into());
    }
    Ok((plan,value))
}

fn matrix(rows:usize,cols:usize,data:Vec<f64>)->Result<MatrixFull<f64>,Error> {
    if rows.checked_mul(cols)!=Some(data.len()) {return Err("invalid symmetry matrix size".into());}
    MatrixFull::from_vec([rows,cols],data).ok_or_else(||"invalid symmetry matrix layout".into())
}
fn orthogonal_matrix(rows:&[Vec<f64>])->Result<MatrixFull<f64>,Error> {
    let n=rows.len();
    if n==0 || rows.iter().any(|r|r.len()!=n || r.iter().any(|v|!v.is_finite())) {return Err("invalid angular symmetry transform".into());}
    let mut data=filled_vec(n.checked_mul(n).ok_or("angular transform overflow")?,0.0,"angular symmetry transform")?;
    for i in 0..n {for j in 0..n {data[i+n*j]=rows[i][j];}}
    for i in 0..n {for j in 0..n {
        let dot=(0..n).map(|k|rows[k][i]*rows[k][j]).sum::<f64>();
        if (dot-if i==j{1.0}else{0.0}).abs()>2e-9 {return Err("nonorthogonal angular symmetry transform".into());}
    }}
    matrix(n,n,data)
}
fn pair_transform(plan:&Plan,b:&Block)->Result<MatrixFull<f64>,Error> {
    let left=&plan.orbitals[b.a];let right=&plan.orbitals[b.b];
    let _=orthogonal_matrix(&left.transform)?;let _=orthogonal_matrix(&right.transform)?;
    if left.parities.len()!=b.nleft || right.parities.len()!=b.nright {return Err("orbital parity layout mismatch".into());}
    let n=b.nleft*b.nright;
    let mut data=filled_vec(n.checked_mul(n).ok_or("pair transform overflow")?,0.0,"pair symmetry transform")?;
    for i in 0..b.nleft {for j in 0..b.nright {for a in 0..b.nleft {for d in 0..b.nright {
        data[i*b.nright+j+n*(a*b.nright+d)]=left.transform[i][a]*right.transform[j][d];
    }}}}
    matrix(n,n,data)
}
fn row_transform(values:Vec<f64>,width:usize,t:&MatrixFull<f64>,to_adapted:bool)->Result<Vec<f64>,Error> {
    let n=t.size[0];let input=matrix(width,n,values)?;
    let mut out=matrix(width,n,filled_vec(width.checked_mul(n).ok_or("row transform overflow")?,0.0,"row basis rotation")?)?;
    _dgemm_full(&input,'N',t,if to_adapted{'N'}else{'T'},&mut out,1.0,0.0);
    Ok(out.data)
}
fn auxiliary_transform(values:&mut [f64],nrows:usize,plan:&Plan,to_adapted:bool)->Result<(),Error> {
    let mut stop=0usize;
    for s in &plan.auxiliary_shells {
        if s.start!=stop || s.parities.len()!=s.size || s.start+s.size>plan.naux {return Err("noncontiguous auxiliary symmetry shells".into());}
        let u=orthogonal_matrix(&s.transform)?;
        if u.size[0]!=s.size {return Err("auxiliary transform dimension mismatch".into());}
        let mut block=filled_vec(s.size.checked_mul(nrows).ok_or("auxiliary block overflow")?,0.0,"auxiliary angular block")?;
        for row in 0..nrows {block[row*s.size..(row+1)*s.size].copy_from_slice(&values[row*plan.naux+s.start..row*plan.naux+s.start+s.size]);}
        let input=matrix(s.size,nrows,block)?;
        let mut out=matrix(s.size,nrows,filled_vec(s.size*nrows,0.0,"rotated auxiliary block")?)?;
        _dgemm_full(&u,if to_adapted{'T'}else{'N'},&input,'N',&mut out,1.0,0.0);
        for row in 0..nrows {values[row*plan.naux+s.start..row*plan.naux+s.start+s.size].copy_from_slice(&out.data[row*s.size..(row+1)*s.size]);}
        stop+=s.size;
    }
    if stop!=plan.naux {return Err("incomplete auxiliary symmetry transform".into());}
    Ok(())
}
fn select_rows(values:&[f64],width:usize,rows:&[usize])->Result<Vec<f64>,Error> {
    let mut out=Vec::new();reserve(&mut out,rows.len().checked_mul(width).ok_or("selected row overflow")?,"independent symmetry rows")?;
    for &r in rows {out.extend_from_slice(values.get(r*width..(r+1)*width).ok_or("symmetry row out of bounds")?);}
    Ok(out)
}

/// Apply the declared symmetry projection irrespective of its diagnostic size.
/// The native coefficients are not claimed to be bitwise unchanged: preserve
/// the removed norm and its worst location for scientific review.
fn pack_projected_block(plan:&Plan,b:&Block,coeff:&mut [f64])->Result<(Vec<f64>,serde_json::Value),Error> {
    if coeff.len()!=b.row_indices.len().checked_mul(plan.naux).ok_or("coefficient shape overflow")?
        || coeff.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite or invalid symmetry coefficient block".into());
    }
    let scale=coeff.iter().fold(1.0_f64,|s,x|s.max(x.abs()));
    let mut packed=Vec::new();reserve(&mut packed,b.value_count,"packed independent coefficients")?;
    let mut maximum=0.0_f64;let mut removed_norm=0.0_f64;let mut total_norm=0.0_f64;
    let mut above_tolerance=0usize;let mut worst_row=0usize;let mut worst_col=0usize;
    for (local,&row) in b.row_indices.iter().enumerate() {
        let sign=plan.orbitals[b.a].parities[row/b.nright]*plan.orbitals[b.b].parities[row%b.nright];
        for col in 0..plan.naux {
            let value=&mut coeff[local*plan.naux+col];
            let scaled=value.abs()/scale;total_norm=total_norm.hypot(scaled);
            if sign==plan.auxiliary_parities[col] {packed.push(*value);} else {
                if scaled>maximum {maximum=scaled;worst_row=row;worst_col=col;}
                removed_norm=removed_norm.hypot(scaled);
                if scaled>2e-8 {above_tolerance+=1;}
                *value=0.0;
            }
        }
    }
    if packed.len()!=b.value_count {return Err("packed coefficient count disagrees with plan".into());}
    Ok((packed,json!({"maximum_scaled_coefficient":maximum,"block_scale":scale,
        "r":b.r,"a":b.a,"b":b.b,"pair_row":worst_row,"auxiliary_column":worst_col,
        "coefficients_above_tolerance":above_tolerance,
        "relative_removed_frobenius_norm":if total_norm>0.0{removed_norm/total_norm}else{0.0}})))
}

pub(super) fn export_response(file:&hdf5::File,mol:&Molecule,run:&PairRun,response_json:&[u8])->Result<(),Error> {
    check_input(mol)?;
    if !mol.ctrl.pbc_coulomb_enabled(&mol.geom) {return Ok(());}
    let lattice:Mat3=std::array::from_fn(|i|std::array::from_fn(|j|run.lattice[i][j]));
    let aux=auxiliary_domain(mol,run,&lattice)?;
    let near_plan=near_field_plan(&aux,&lattice,mol.ctrl.pbc_coulomb_near_layers)?;
    let (bases,mixtures,raw_components)=components(mol,run,&lattice)?;
    let (plan,mut plan_json)=make_plan(mol,run,&lattice,&aux,&mixtures)?;
    let mut groups:BTreeMap<PairKey,Vec<(&ComponentKey,f64)>>=BTreeMap::new();
    for (component,&weight) in &mixtures {groups.entry(component.pair).or_default().push((component,weight));}
    let offsets=&run.pair_model.cell_ao_offsets;
    let largest_pair=plan.blocks.iter().map(|b|b.nleft*b.nright).max().unwrap_or(0);
    let metric_size=aux.nao.checked_mul(aux.nao).ok_or("metric size overflow")?;
    let work_elements=metric_size.checked_mul(8).and_then(|m|largest_pair.checked_mul(aux.nao).and_then(|b|b.checked_mul(5)).and_then(|b|m.checked_add(b)))
        .and_then(|n|plan.nrows.checked_mul(8).and_then(|m|n.checked_add(m))).ok_or("symmetry fitting workspace overflow")?;
    let work_bytes=byte_count::<f64>(work_elements)?;
    let budget=memory_budget(mol)?;let available=remaining_budget(budget,work_bytes,"symmetry density fitting")?;
    let mut metric=filled_vec(metric_size,0.0,"finite fitting metric")?;
    let mut metric_calls=0usize;
    for (is,left) in aux.shells.iter().enumerate() {for right in &aux.shells[..=is] {
        let mut native=Native::new();native.append_shell(left.number,left.center,&left.shell)?;native.append_shell(right.number,right.center,&right.shell)?;
        let ni=left.shell.size();let nj=right.shell.size();
        let raw=shell_integral(&native,Integral::Metric,&[ni,nj],available)?;metric_calls+=1;
        for j in 0..nj {for i in 0..ni {let row=left.domain_offset+i;let col=right.domain_offset+j;
            metric[row*aux.nao+col]=raw[i+ni*j];metric[col*aux.nao+row]=raw[i+ni*j];}}
    }}
    let mut aux_moments=filled_vec(aux.nao.checked_mul(4).ok_or("aux moments overflow")?,0.0,"auxiliary moments")?;
    for i in 0..aux.nao {aux_moments[4*i]=aux.charge[i];aux_moments[4*i+1..4*i+4].copy_from_slice(&aux.dipole[i]);}
    let aux_moment_matrix=matrix(4,aux.nao,aux_moments.clone())?;
    let projector=fit::FitProjector::new(metric,aux.nao,aux_moments,mol.ctrl.pbc_coulomb_fit_rcond)?;
    let group=file.create_group("coulomb_ri")?;
    group.new_attr::<u32>().create("schema_version")?.write_scalar(&3u32)?;
    group.new_attr::<u8>().create("complete")?.write_scalar(&0u8)?;
    for (key,value) in [("schema","rest.rrs_pbc.coulomb_ri.v3"),("kernel","full_coulomb"),("boundary","open_transverse_1d"),
        ("definition","symmetry_packed_density_expansion"),("matrix_order","C"),("near_field_storage","positive_transpose")] {write_string(&group,key,value)?;}
    let chunk=plan.packed_size.min(65536).max(1);
    let mut builder=group.new_dataset::<f64>().shape(plan.packed_size).chunk(chunk);
    if hdf5::filters::deflate_available() {builder=builder.shuffle().deflate(1);}
    let dataset=builder.create("coefficients_packed")?;
    let mut pair_moments:Vec<Option<Vec<f64>>>=(0..plan.blocks.len()).map(|_|None).collect();
    let mut selected_calls=0usize;let mut moment_calls=0usize;let mut fitted_rows=0usize;
    let mut max_forbidden=0.0_f64;let mut moment_error=0.0_f64;
    let mut quality=fit::QualityAudit::default();
    quality.recommended_layers("pbc_coulomb_aux_layers",aux.half_width as usize,aux.required_half_width)?;
    quality.recommended_layers("pbc_coulomb_near_layers",near_plan.exported_half_width,near_plan.minimum_exported_half_width)?;
    let mut projection_maximum=serde_json::Value::Null;
    let mut projection_norm_maximum=0.0_f64;
    let mut charge_overlap_error=0.0_f64;
    let blocks:BTreeMap<_,_>=run.pair_model.real_space_blocks.iter().map(|b|(b.r,b)).collect();
    let cell_nao=*offsets.last().ok_or("missing orbital offsets")?;
    for (ib,pair) in run.pair_model.pairs.iter().enumerate() {
        let b=&plan.blocks[ib];if b.representative!=ib {continue;}
        let nrows=b.nleft*b.nright;
        let mut raw=filled_vec(nrows.checked_mul(aux.nao).ok_or("raw symmetry rows overflow")?,0.0,"one independent atom pair")?;
        let mut moments=filled_vec(nrows*4,0.0,"one independent pair moments")?;
        for &(component,weight) in groups.get(&pair.key).ok_or("missing density components")? {
            let left=&bases[component.left_basis];let right=&bases[component.right_basis];
            for a in &left.shells {for d in &right.shells {
                let na=a.size();let nb=d.size();let mut native=Native::new();
                native.append_shell(left.number,from_bits(component.left_center),a)?;
                native.append_shell(right.number,from_bits(component.right_center),d)?;
                let charge=shell_integral(&native,Integral::Overlap,&[na,nb],available)?;
                let dipole=shell_integral(&native,Integral::Position,&[na,nb,3],available)?;moment_calls+=2;
                for j in 0..nb {for i in 0..na {let row=(a.offset+i)*b.nright+d.offset+j;
                    moments[4*row]+=weight*charge[i+na*j];for k in 0..3 {moments[4*row+1+k]+=weight*dipole[i+na*(j+nb*k)];}}}
                for p in &aux.shells {
                    let mut native=Native::new();native.append_shell(left.number,from_bits(component.left_center),a)?;
                    native.append_shell(right.number,from_bits(component.right_center),d)?;native.append_shell(p.number,p.center,&p.shell)?;
                    let np=p.shell.size();let integral=shell_integral(&native,Integral::ThreeCenter,&[na,nb,np],available)?;selected_calls+=1;
                    for k in 0..np {for j in 0..nb {for i in 0..na {let row=(a.offset+i)*b.nright+d.offset+j;
                        raw[row*aux.nao+p.domain_offset+k]+=weight*integral[i+na*(j+nb*k)];}}}
                }
            }}
        }
        let expected=&blocks.get(&b.r).ok_or("missing S block")?.overlap;
        if moments.iter().any(|x| !x.is_finite()) {return Err("nonfinite native density moments".into());}
        for i in 0..b.nleft {for j in 0..b.nright {let row=i*b.nright+j;
            let s=expected[offsets[b.a]+i+cell_nao*(offsets[b.b]+j)];
            let error=(moments[4*row]-s).abs();
            quality.observe("density_charge_overlap", "density_export",
                "native density charge differs from S(R); using S(R) as the charge constraint",
                error,5e-10,json!({"r":b.r,"a":b.a,"b":b.b,"row":row}))?;
            charge_overlap_error=charge_overlap_error.max(error);
            moments[4*row]=s;
        }}
        let transform=pair_transform(&plan,b)?;
        let raw=row_transform(raw,aux.nao,&transform,true)?;
        let adapted_moments=row_transform(moments.clone(),4,&transform,true)?;
        let (mut coeff,error)=projector.fit_rows(select_rows(&raw,aux.nao,&b.row_indices)?,b.row_indices.len(),
            &select_rows(&adapted_moments,4,&b.row_indices)?)?;
        drop(raw);moment_error=moment_error.max(error);fitted_rows+=b.row_indices.len();
        auxiliary_transform(&mut coeff,b.row_indices.len(),&plan,true)?;
        let (packed,projection)=pack_projected_block(&plan,b,&mut coeff)?;
        let forbidden=projection["maximum_scaled_coefficient"].as_f64().ok_or("invalid projection audit")?;
        quality.observe("symmetry_forbidden_coefficient", "density_symmetry_projection",
            "symmetry-forbidden fitted coefficients exceed the audit tolerance; explicit symmetry projection was applied",
            forbidden,2e-8,projection.clone())?;
        if projection_maximum.is_null() || forbidden>max_forbidden {projection_maximum=projection.clone();}
        max_forbidden=max_forbidden.max(forbidden);
        projection_norm_maximum=projection_norm_maximum.max(projection["relative_removed_frobenius_norm"].as_f64().unwrap());
        dataset.write_slice(&packed,b.value_offset..b.value_offset+b.value_count)?;
        // Reconstruct a single block to verify the unchanged four constraints.
        auxiliary_transform(&mut coeff,b.row_indices.len(),&plan,false)?;
        let mut expanded=filled_vec(nrows*aux.nao,0.0,"one reconstructed density block")?;
        for (local,&row) in b.row_indices.iter().enumerate() {
            expanded[row*aux.nao..(row+1)*aux.nao].copy_from_slice(&coeff[local*aux.nao..(local+1)*aux.nao]);
            if b.r==[0;3] && b.a==b.b {let reverse=(row%b.nright)*b.nright+row/b.nright;
                expanded[reverse*aux.nao..(reverse+1)*aux.nao].copy_from_slice(&coeff[local*aux.nao..(local+1)*aux.nao]);}
        }
        let expanded=row_transform(expanded,aux.nao,&transform,false)?;
        let native=matrix(aux.nao,nrows,expanded)?;
        let mut observed=matrix(4,nrows,filled_vec(4*nrows,0.0,"reconstructed moments")?)?;
        _dgemm_full(&aux_moment_matrix,'N',&native,'N',&mut observed,1.0,0.0);
        for (index,(got,want)) in observed.data.iter().zip(&moments).enumerate() {
            let error=(got-want).abs()/want.abs().max(1.0);moment_error=moment_error.max(error);
            quality.observe("symmetry_reconstructed_moment", "density_symmetry_projection",
                "reconstructed charge/dipole residual exceeds the audit tolerance; retaining the symmetry-projected density",
                error,fit::MOMENT_TOLERANCE,json!({"r":b.r,"a":b.a,"b":b.b,"row":index/4,"moment":index%4}))?;
        }
        pair_moments[ib]=Some(moments);
    }
    let mut indices=Vec::new();reserve(&mut indices,plan.nrows,"density indices")?;
    let mut charges=Vec::new();reserve(&mut charges,plan.nrows,"density charges")?;
    let mut dipoles=Vec::new();reserve(&mut dipoles,plan.nrows,"density dipoles")?;
    for b in &plan.blocks {
        let stored=pair_moments[b.representative].as_ref().ok_or("missing representative moments")?;
        let reference=&blocks.get(&b.r).ok_or("missing reconstructed S block")?.overlap;
        for i in 0..b.nleft {for j in 0..b.nright {
            let row=if b.transpose {j*b.nleft+i}else{i*b.nright+j};
            let ai=offsets[b.a]+i;let aj=offsets[b.b]+j;
            let expected=reference[ai+cell_nao*aj];
            let error=(stored[4*row]-expected).abs();
            quality.observe("exchange_density_charge_overlap", "density_export",
                "exchange-reconstructed density charge differs from S(R); retaining the declared exchange projection",
                error,5e-10,json!({"r":b.r,"a":b.a,"b":b.b,"row":row}))?;
            charge_overlap_error=charge_overlap_error.max(error);
            indices.push([b.r[0],b.r[1],b.r[2],checked_i32(ai)?,checked_i32(aj)?]);charges.push(expected);
            dipoles.push([stored[4*row+1],stored[4*row+2],stored[4*row+3]]);
        }}
    }
    let mut fit_audit=projector.audit();fit_audit["charge_dipole_max_scaled_error"]=json!(moment_error);
    fit_audit["finite_q_witness_performed"]=json!(false);fit_audit["finite_q_witness_location"]=json!("mandatory tools4pbc load check");
    fit_audit["symmetry_forbidden_max_scaled_coefficient"]=json!(max_forbidden);
    fit_audit["symmetry_forbidden_audit_tolerance"]=json!(2e-8);
    fit_audit["symmetry_projection_worst_coefficient"]=projection_maximum.clone();
    fit_audit["symmetry_projection_max_block_relative_removed_norm"]=json!(projection_norm_maximum);
    quality.include(&fit_audit);quality.write_to(&mut fit_audit);
    fit_audit["witness_is_global_error_bound"]=json!(false);
    write_json(&group,"fit_audit_json",&fit_audit)?;drop(projector);
    plan_json["numerical_audit"]=json!({"forbidden_max_scaled_coefficient":max_forbidden,
        "forbidden_tolerance":2e-8,"reconstructed_moment_max_scaled_error":moment_error,
        "moment_tolerance":fit::MOMENT_TOLERANCE,"policy":"exact symmetry sectors; no magnitude-based sparsification"});
    plan_json["numerical_audit"]["projection_worst_coefficient"]=projection_maximum;
    plan_json["numerical_audit"]["projection_max_block_relative_removed_norm"]=json!(projection_norm_maximum);
    quality.write_to(&mut plan_json["numerical_audit"]);
    write_json(&group,"coefficient_symmetry_json",&plan_json)?;
    let near=near_field_integrals(&near_plan,&aux,&lattice,remaining_budget(budget,byte_count::<f64>(near_plan.matrix_size)?,"near field")?)?;
    let first=near.translations.iter().position(|r|*r==[0;3]).ok_or("missing zero near-field block")?;
    let square=aux.primitive_nao*aux.primitive_nao;
    let positive=NearFieldOutput{translations:near.translations[first..].to_vec(),correction:near.correction[first*square..].to_vec(),maximum_abs_by_translation:near.maximum_abs_by_translation[first..].to_vec()};
    super::legacy::write_kernel_and_density_metadata(&group,&aux,&near_plan,&positive,response_json,&indices,&charges,&dipoles)?;
    let mut export_audit=json!({"schema":"rest.rrs_pbc.coulomb_density_audit.v3",
        "raw_integrals_saved":false,"metric_saved":false,"fit_applied":true,"arbitrary_q_supported":true,
        "written_density_rows":plan.nrows,"independently_fitted_rows":fitted_rows,"domain_aux_count":aux.nao,
        "primitive_aux_count":aux.primitive_nao,"auxiliary_required_half_width":aux.required_half_width,
        "auxiliary_exported_half_width":aux.half_width,"auxiliary_requested_half_width":mol.ctrl.pbc_coulomb_aux_layers,
        "finite_fit_domain":true,"domain_convergence_not_established":true,
        "coefficient_logical_bytes":byte_count::<f64>(plan.nrows.checked_mul(aux.nao).ok_or("coefficient size overflow")?)?,
        "coefficient_packed_logical_bytes":byte_count::<f64>(plan.packed_size)?,"coefficient_storage_bytes":dataset.storage_size(),
        "coefficient_storage":"symmetry-adapted independent rows/sectors; chunked float64 shuffle/deflate",
        "symmetry_scope":"R=0 exchange plus verified pointwise finite-domain involution; other group operations remain explicit",
        "raw_density_components":raw_components,"bitwise_deduplicated_density_components":mixtures.len(),
        "metric_shell_calls":metric_calls,"selected_three_center_shell_calls":selected_calls,"pair_moment_1e_shell_calls":moment_calls,
        "near_field_2c_shell_calls":near_plan.shell_calls,"total_native_shell_calls":metric_calls+selected_calls+moment_calls+near_plan.shell_calls,
        "pair_density_charge_vs_exported_overlap_max_error":charge_overlap_error,"export_working_estimate_bytes":work_bytes,
        "near_field_decomposition":{"definition":"D_R=original-smooth; both endpoints smoothed","storage":"nonnegative R; negative blocks reconstructed by transpose",
            "exported_half_width":near_plan.exported_half_width,"beta_bohr_inverse_squared":near_plan.beta},
        "four_center_integrals":false,"binding":"source_response_basis_json plus coefficient_symmetry_json"});
    quality.write_to(&mut export_audit);
    write_json(&group,"audit_json",&export_audit)?;
    group.new_attr::<u8>().create("quality_passed")?.write_scalar(&u8::from(export_audit["quality_passed"]==true))?;
    file.flush()?;group.attr("complete")?.write_scalar(&1u8)?;file.flush()?;
    println!("RRS Coulomb symmetry representation: {} logical density rows, {fitted_rows} independently fitted; {} / {} coefficient entries stored",plan.nrows,plan.packed_size,plan.nrows*aux.nao);
    Ok(())
}

#[cfg(test)]
mod symmetry_tests {
    use super::*;

    #[test]
    fn projection_continues_above_tolerance_and_records_removed_information() {
        let plan=Plan{schema:"rest.rrs_pbc.coefficient_symmetry.v1".into(),periodic_dim:1,
            orbitals:vec![AngularBasis{transform:vec![vec![1.,0.],vec![0.,1.]],parities:vec![1,-1]}],
            auxiliary_shells:vec![],auxiliary_parities:vec![1,-1],nrows:4,naux:2,packed_size:3,blocks:vec![]};
        let block=Block{r:[0;3],a:0,b:0,first_row:0,nleft:2,nright:2,representative:0,
            transpose:false,row_indices:vec![0,1,3],value_offset:0,value_count:3};
        // Even a material finite projection is advisory, rather than merely
        // testing a slightly enlarged acceptance threshold.
        let mut coefficients=vec![1.,2.041379633e-8,0.03,2.,-1.,0.07];
        let (packed,audit)=pack_projected_block(&plan,&block,&mut coefficients).unwrap();
        assert_eq!(packed,vec![1.,2.,-1.]);
        assert_eq!(coefficients,vec![1.,0.,0.,2.,-1.,0.]);
        assert_eq!(audit["maximum_scaled_coefficient"],0.035);
        assert_eq!(audit["pair_row"],3);
        assert_eq!(audit["auxiliary_column"],1);
        assert_eq!(audit["coefficients_above_tolerance"],2);
        assert!(audit["relative_removed_frobenius_norm"].as_f64().unwrap()>0.01);
        coefficients[0]=f64::NAN;
        assert!(pack_projected_block(&plan,&block,&mut coefficients).is_err());
    }

    #[test]
    fn native_adapted_row_rotation_roundtrip() {
        let angle=0.37_f64;let(c,s)=(angle.cos(),angle.sin());
        let transform=orthogonal_matrix(&vec![vec![c,-s],vec![s,c]]).unwrap();
        let source=vec![0.7,-0.2,1.3,0.8,0.5,-0.9];
        let adapted=row_transform(source.clone(),3,&transform,true).unwrap();
        for k in 0..3 {
            assert!((adapted[k]-(c*source[k]+s*source[3+k])).abs()<2e-15);
            assert!((adapted[3+k]-(-s*source[k]+c*source[3+k])).abs()<2e-15);
        }
        let restored=row_transform(adapted,3,&transform,false).unwrap();
        for (a,b) in restored.iter().zip(&source) {assert!((a-b).abs()<2e-15);}
    }

    #[test]
    fn auxiliary_shell_rotation_and_pair_tensor_product() {
        let angle=0.61_f64;let(c,s)=(angle.cos(),angle.sin());
        let u=vec![vec![c,-s],vec![s,c]];
        let plan=Plan{schema:"rest.rrs_pbc.coefficient_symmetry.v1".into(),periodic_dim:2,
            orbitals:vec![AngularBasis{transform:u.clone(),parities:vec![1,-1]}],
            auxiliary_shells:vec![AuxBasis{start:0,size:2,transform:u.clone(),parities:vec![1,-1]}],
            auxiliary_parities:vec![1,-1],nrows:4,naux:2,packed_size:3,blocks:vec![]};
        let block=Block{r:[0;3],a:0,b:0,first_row:0,nleft:2,nright:2,representative:0,
            transpose:false,row_indices:vec![0,1,3],value_offset:0,value_count:3};
        let t=pair_transform(&plan,&block).unwrap();
        for i in 0..2 {for j in 0..2 {for a in 0..2 {for b in 0..2 {
            assert!((t.data[i*2+j+4*(a*2+b)]-u[i][a]*u[j][b]).abs()<1e-15);
        }}}}
        let source=vec![0.8,-0.3,0.1,0.4];let mut values=source.clone();
        auxiliary_transform(&mut values,2,&plan,true).unwrap();
        for r in 0..2 {
            assert!((values[r*2]-(c*source[r*2]+s*source[r*2+1])).abs()<2e-15);
        }
        auxiliary_transform(&mut values,2,&plan,false).unwrap();
        for(a,b)in values.iter().zip(&source){assert!((a-b).abs()<2e-15);}
        assert!(select_rows(&source,2,&[2]).is_err());
    }
}
